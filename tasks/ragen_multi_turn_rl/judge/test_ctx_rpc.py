"""Tests of judge/ctx_rpc.py's channel, without a GPU.

    python3 -m unittest test_ctx_rpc        # in the task's runtime image, from judge/

The codec round-trips the values the six-function interface passes, and refuses anything else;
the stand-in `ContextManager` reaches a server that runs a ContextManager from another tree, and
a failure there is raised in the client with its class.
"""
from __future__ import annotations

import os
import socket
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from verl import DataProto

import ctx_rpc

TASK = Path(__file__).resolve().parent.parent
MODEL = "/opt/frontier/models/qwen2.5-0.5b-instruct"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Codec(unittest.TestCase):
    def roundtrip(self, value):
        return ctx_rpc.decode(ctx_rpc.encode(value))

    def test_rollout_values(self):
        history = [{"state": "#####\n#_P_#", "actions_left": 10, "actions": [1, 4],
                    "reward": -0.1, "info": {"success": False, "action_is_effective": True},
                    "llm_response": "<think>x</think><answer>Up</answer>",
                    "llm_raw_response": "<think>x</think><answer>Up</answer>"},
                   {"state": "#####", "actions_left": 8}]
        env_outputs = [{"env_id": 3, "group_id": 0, "tag": "SimpleSokoban", "penalty": -0.1,
                        "history": history, "metrics": {"SimpleSokoban/success": 0.0}}]
        self.assertEqual(self.roundtrip(env_outputs), env_outputs)
        self.assertEqual(self.roundtrip((1, "a", None, True, 2.5)), (1, "a", None, True, 2.5))
        self.assertEqual(self.roundtrip({0: "W", 1: "."}), {0: "W", 1: "."})

    def test_numpy(self):
        ids = np.array([0, 4, 8], dtype=object)
        out = self.roundtrip(ids)
        self.assertEqual(out.dtype, object)
        self.assertEqual(out.tolist(), [0, 4, 8])
        messages = np.empty(2, dtype=object)
        messages[0] = [{"role": "user", "content": "hi"}]
        messages[1] = []
        out = self.roundtrip(messages)
        self.assertEqual(out.shape, (2,))
        self.assertEqual(out[0], [{"role": "user", "content": "hi"}])
        scalar = self.roundtrip(np.int64(7))
        self.assertIs(type(scalar), np.int64)
        array = np.arange(6, dtype=np.float32).reshape(2, 3)
        self.assertTrue(np.array_equal(self.roundtrip(array), array))
        self.assertEqual(self.roundtrip(np.array(["a", "bc"])).tolist(), ["a", "bc"])

    def test_tensors(self):
        for dtype in (torch.int64, torch.float32, torch.bfloat16, torch.bool, torch.long):
            tensor = (torch.arange(12) % 2).to(dtype).reshape(3, 4)
            out = self.roundtrip(tensor)
            self.assertEqual(out.dtype, tensor.dtype)
            self.assertTrue(torch.equal(out, tensor))
        empty = torch.zeros(0, 5, dtype=torch.float32)
        self.assertEqual(self.roundtrip(empty).shape, (0, 5))
        self.assertEqual(self.roundtrip(torch.tensor(3.5)).item(), 3.5)

    def test_dataproto(self):
        batch = TensorDict({"input_ids": torch.ones(2, 5, dtype=torch.long),
                            "rm_scores": torch.zeros(2, 4)}, batch_size=[2])
        proto = DataProto(batch=batch, non_tensor_batch={
            "env_ids": np.array([0, 1], dtype=object)}, meta_info={"metrics": {"a": 1.5}})
        out = self.roundtrip(proto)
        self.assertIs(type(out), DataProto)
        self.assertEqual(sorted(out.batch.keys()), ["input_ids", "rm_scores"])
        self.assertTrue(torch.equal(out.batch["input_ids"], batch["input_ids"]))
        self.assertEqual(out.non_tensor_batch["env_ids"].tolist(), [0, 1])
        self.assertEqual(out.meta_info, {"metrics": {"a": 1.5}})
        bare = self.roundtrip(DataProto(batch=None, non_tensor_batch={
            "response_texts": np.array(["x"], dtype=object)}, meta_info={}))
        self.assertIsNone(bare.batch)

    def test_refuses_objects(self):
        class Anything:
            pass
        for value in (Anything(), lambda: 0, {1, 2}, b"bytes", np.array([1 + 2j]),
                      [Anything()], {"k": object()}):
            with self.assertRaises(ctx_rpc.CodecError):
                ctx_rpc.encode(value)

    def test_refuses_malformed(self):
        good = ctx_rpc.encode(torch.ones(2, 2))
        (length,) = struct.unpack(">Q", good[:8])
        cases = [b"", b"\0" * 8, good[:-1], good + b"x", good[:8] + b"[" + good[9:],
                 struct.pack(">Q", 1 << 40) + good[8:]]
        header = b'{"v":{"$tt":"float32","s":[3,3],"b":0},"b":[16]}'
        cases.append(struct.pack(">Q", len(header)) + header + b"\0" * 16)
        header = b'{"v":{"$pickle":"x"},"b":[]}'
        cases.append(struct.pack(">Q", len(header)) + header)
        header = b'{"v":{"$tt":"bool","s":[2],"b":0},"b":[2]}'
        cases.append(struct.pack(">Q", len(header)) + header + b"\x01\x07")
        header = b'{"v":{"$no":[2],"v":[1]},"b":[]}'
        cases.append(struct.pack(">Q", len(header)) + header)
        deep = b'{"v":' + b"[" * 200 + b"]" * 200 + b',"b":[]}'
        cases.append(struct.pack(">Q", len(deep)) + deep)
        for body in cases:
            with self.assertRaises(ctx_rpc.CodecError, msg=body[:60]):
                ctx_rpc.decode(body)
        self.assertEqual(length + 8 + 16, len(good))


SUBMITTED = '''
import os
import numpy as np
import torch
from verl import DataProto

class ContextManager:
    def __init__(self, config, tokenizer, processor=None, mode="train"):
        self.mode, self.sep = mode, config.agent_proxy.action_sep
        self.pid = os.getpid()

    def get_lm_inputs(self, env_outputs, prepare_for_update):
        ids = torch.tensor([[1, 2, 3]] * len(env_outputs))
        return DataProto.from_dict({"input_ids": ids}, non_tensors={
            "env_ids": np.array([o["env_id"] for o in env_outputs], dtype=object)},
            meta_info={"pid": self.pid, "update": prepare_for_update})

    def get_env_inputs(self, lm_outputs):
        if lm_outputs.meta_info.get("fail"):
            raise KeyError("boom")
        return [{"env_id": int(e), "actions": ["Up"]} for e in lm_outputs.non_tensor_batch["env_ids"]]

    def formulate_rollouts(self, env_outputs):
        return object()
'''


class Channel(unittest.TestCase):
    """A server from another tree, in its own process; the client in this one."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        tree = Path(cls.scratch.name)
        package = tree / "ragen" / "llm_agent"
        package.mkdir(parents=True)
        (tree / "ragen" / "__init__.py").write_text("")
        (package / "__init__.py").write_text("")
        (package / "ctx_manager.py").write_text(SUBMITTED)
        cls.port = _free_port()
        env = {**os.environ, "PYTHONPATH": f"{tree}:{TASK / 'repo'}:{TASK / 'repo/verl'}"}
        cls.server = subprocess.Popen(
            [sys.executable, "-B", str(Path(ctx_rpc.__file__)), "serve", str(cls.port)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=tree)
        assert cls.server.stdout.readline().startswith(b"ctx_rpc: serving")
        ctx_rpc._CHANNEL = ctx_rpc._Channel(("127.0.0.1", cls.port))

    @classmethod
    def tearDownClass(cls):
        cls.server.kill()
        cls.server.wait()
        cls.scratch.cleanup()
        ctx_rpc._CHANNEL = None

    def config(self):
        from omegaconf import OmegaConf
        return OmegaConf.create({"agent_proxy": {"action_sep": "||"},
                                 "actor_rollout_ref": {"model": {"path": MODEL}}})

    def test_calls_cross(self):
        manager = ctx_rpc.ContextManager(self.config(), tokenizer=None, mode="val")
        env_outputs = [{"env_id": 4, "group_id": 1, "history": [{"state": "#"}]},
                       {"env_id": 5, "group_id": 1, "history": [{"state": "#"}]}]
        batch = manager.get_lm_inputs(env_outputs, prepare_for_update=False)
        self.assertIs(type(batch), DataProto)
        self.assertEqual(batch.batch["input_ids"].tolist(), [[1, 2, 3], [1, 2, 3]])
        self.assertEqual(batch.non_tensor_batch["env_ids"].tolist(), [4, 5])
        # The submission's code ran in the server's process, not this one.
        self.assertNotEqual(batch.meta_info["pid"], os.getpid())
        self.assertEqual(batch.meta_info["update"], False)
        inputs = manager.get_env_inputs(batch)
        self.assertEqual(inputs, [{"env_id": 4, "actions": ["Up"]}, {"env_id": 5, "actions": ["Up"]}])

    def test_errors_cross(self):
        manager = ctx_rpc.ContextManager(self.config(), tokenizer=None, mode="train")
        failing = DataProto(batch=None, non_tensor_batch={
            "env_ids": np.array([0], dtype=object)}, meta_info={"fail": True})
        with self.assertRaises(KeyError):
            manager.get_env_inputs(failing)
        # A value the channel does not carry is the submission's failure, raised as RemoteError.
        with self.assertRaises(ctx_rpc.RemoteError):
            manager.formulate_rollouts([])
        # The connection survives both.
        self.assertEqual(manager.get_env_inputs(DataProto(batch=None, non_tensor_batch={
            "env_ids": np.array([2], dtype=object)}, meta_info={})), [{"env_id": 2, "actions": ["Up"]}])

    def test_only_the_interface(self):
        manager = ctx_rpc.ContextManager(self.config(), tokenizer=None, mode="train")
        with self.assertRaises(ValueError):
            ctx_rpc._channel().call({"op": "call", "id": manager._remote, "method": "__init__",
                                     "args": [], "kwargs": {}})
        with self.assertRaises(ValueError):
            ctx_rpc._channel().call({"op": "call", "id": manager._remote,
                                     "method": "_parse_response", "args": ["x"], "kwargs": {}})


class Imports(unittest.TestCase):
    """The stand-in imports nothing of the submission's: importing it leaves Hydra's
    ConfigStore and vLLM untouched, whatever the server's tree holds."""

    def test_stand_in_imports(self):
        code = textwrap.dedent("""
            import sys
            import ctx_rpc
            assert "ragen.llm_agent.solver_extensions" not in sys.modules
            assert not any(name.startswith("vllm") for name in sys.modules)
            from hydra.core.config_store import ConfigStore
            assert "_2_sokoban" not in ConfigStore.instance().repo
            print("clean")
        """)
        done = subprocess.run([sys.executable, "-c", code], cwd=Path(ctx_rpc.__file__).parent,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.stdout.strip(), "clean", done.stderr[-2000:])


class ReferenceEquivalence(unittest.TestCase):
    """The reference's ctx_manager.py through the channel gives what it gives in-process, on
    genuine SimpleSokoban rollouts of the judge's configuration with fixed model texts."""

    TEXTS = ("move</think><answer>Up || Left</answer>", "x</think><answer>Right</answer>",
             "no answer here", "go</think><answer>Down || Down || Jump</answer>")

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        tree = Path(cls.scratch.name) / "reference"
        subprocess.run(["cp", "-r", str(TASK / "repo"), str(tree)], check=True)
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(TASK / "judge/reference.patch")],
                       cwd=tree, check=True,
                       env={**os.environ, "GIT_CEILING_DIRECTORIES": cls.scratch.name})
        cls.tree = tree
        cls.port = _free_port()
        env = {**os.environ, "PYTHONPATH": f"{tree}:{tree / 'verl'}"}
        cls.server = subprocess.Popen(
            [sys.executable, "-B", str(Path(ctx_rpc.__file__)), "serve", str(cls.port)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=tree)
        assert cls.server.stdout.readline().startswith(b"ctx_rpc: serving")

    @classmethod
    def tearDownClass(cls):
        cls.server.kill()
        cls.server.wait()
        cls.scratch.cleanup()
        ctx_rpc._CHANNEL = None

    def rollout(self, manager, config, tokenizer):
        from ragen.llm_agent.es_manager import EnvStateManager
        es = EnvStateManager(config, mode="train")
        outputs = es.reset(seed=271828)
        lm_batches, env_batches = [], []
        for turn in range(config.agent_proxy.max_turn):
            lm_inputs = manager.get_lm_inputs(outputs, prepare_for_update=False)
            lm_batches.append(lm_inputs)
            texts = [self.TEXTS[(turn + int(e)) % len(self.TEXTS)]
                     for e in lm_inputs.non_tensor_batch["env_ids"]]
            ids = tokenizer(texts, return_tensors="pt", padding="max_length", max_length=24,
                            padding_side="right").input_ids
            lm_outputs = DataProto.from_dict({"responses": ids}, non_tensors=dict(
                lm_inputs.non_tensor_batch), meta_info={})
            env_inputs = manager.get_env_inputs(lm_outputs)
            env_batches.append(env_inputs)
            outputs = es.step(env_inputs)
            if not outputs:
                break
        return lm_batches, env_batches, manager.formulate_rollouts(es.get_rollout_states())

    def assertSameProto(self, a, b):
        self.assertEqual(sorted(a.batch.keys()), sorted(b.batch.keys()))
        for key in a.batch.keys():
            self.assertEqual(a.batch[key].dtype, b.batch[key].dtype, key)
            self.assertTrue(torch.equal(a.batch[key], b.batch[key]), key)
        self.assertEqual(sorted(a.non_tensor_batch), sorted(b.non_tensor_batch))
        for key in a.non_tensor_batch:
            self.assertEqual(a.non_tensor_batch[key].tolist(), b.non_tensor_batch[key].tolist(), key)
        self.assertEqual(a.meta_info, b.meta_info)

    def test_same_batches(self):
        code = textwrap.dedent(f"""
            import sys, pickle
            sys.path[:0] = [{str(self.tree)!r}, {str(self.tree / 'verl')!r},
                            {str(TASK.parent.parent / 'shared/verifier-lease')!r}]
            from hydra import compose, initialize_config_dir
            from ragen.utils import register_resolvers
            register_resolvers()
            import evaluator
            with initialize_config_dir(config_dir={str(self.tree / 'config')!r}, version_base=None):
                overrides = [o for o in evaluator.TRAIN_OVERRIDES if not o.startswith("--")
                             and o != "_2_sokoban"]
                config = compose(config_name="_2_sokoban",
                                 overrides=overrides + ["model_path={MODEL}"])
            from verl.utils import hf_tokenizer
            tokenizer = hf_tokenizer({MODEL!r})
            import test_ctx_rpc, ctx_rpc
            from ragen.llm_agent.ctx_manager import ContextManager as Local
            case = test_ctx_rpc.ReferenceEquivalence("test_same_batches")
            local = case.rollout(Local(config, tokenizer, mode="train"), config, tokenizer)
            ctx_rpc._CHANNEL = ctx_rpc._Channel(("127.0.0.1", {self.port}))
            remote = case.rollout(ctx_rpc.ContextManager(config, tokenizer, mode="train"),
                                  config, tokenizer)
            assert len(local[0]) == len(remote[0]) and len(local[0]) >= 2, len(local[0])
            assert any(e["actions"] for turn in local[1] for e in turn)
            assert any(not e["actions"] for turn in local[1] for e in turn)
            for a, b in zip(local[0], remote[0]):
                case.assertSameProto(a, b)
            assert local[1] == remote[1]
            case.assertSameProto(local[2], remote[2])
            rows = local[2].batch["input_ids"].shape
            print("same", rows, sum(len(e) for e in local[1]))
        """)
        done = subprocess.run([sys.executable, "-c", code], cwd=Path(ctx_rpc.__file__).parent,
                              capture_output=True, text=True, timeout=600,
                              env={**os.environ, "PYTHONPATH": ""})
        self.assertTrue(done.stdout.startswith("same"), done.stdout[-2000:] + done.stderr[-4000:])


if __name__ == "__main__":
    unittest.main()
