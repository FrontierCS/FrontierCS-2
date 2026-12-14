"""The submission's trajectory construction, served from a container of its own.

The PPO run's `main` container holds only trusted code: the starter's train.py, veRL, vLLM and
the judge's hooks. The submission's `ragen/llm_agent/ctx_manager.py` and
`ragen/llm_agent/solver_extensions/` run in the runner's CPU-only companion container `ctx`,
behind `serve` below. In `main`, `ragen/llm_agent/ctx_manager.py` is replaced with a stand-in
whose `ContextManager` forwards the four methods the rollout loop calls (`get_lm_inputs`,
`get_env_inputs`, `formulate_rollouts` and the constructor) to the submission's own class over
one TCP connection, so nothing the submission imports, registers or patches reaches the
trainer, the vLLM engine or their configuration.

What crosses the connection is data alone, both ways: None, bools, ints, floats, strings, lists,
tuples and dicts of them; NumPy scalars and arrays (object arrays of those values, or numeric
arrays); torch tensors of a numeric dtype; and veRL `DataProto`s built of them. A message is an
8-byte length, a JSON header and the raw buffers of the arrays and tensors it names. Nothing is
unpickled, and a reply that is malformed, too large or of another shape is the submission's
failure: the client raises `RemoteError`, which ends the PPO run.

    python3 ctx_rpc.py serve PORT    # in `ctx`, from the submission's tree (PYTHONPATH)
"""
from __future__ import annotations

import json
import socket
import struct
import sys
import threading
import time

PORT = 7501
MAX_MESSAGE_BYTES = 256 * 1024 * 1024
MAX_DEPTH = 64
CONNECT_SECONDS = 300
CALL_SECONDS = 600
METHODS = ("get_lm_inputs", "get_env_inputs", "formulate_rollouts")
# The builtin exceptions a failure of the submission's code is raised again as, by name, so that
# the run's diagnostics name the class as they did when the code ran in the trainer's process.
BUILTIN_ERRORS = {cls.__name__: cls for cls in (
    ValueError, TypeError, RuntimeError, KeyError, IndexError, AttributeError, AssertionError,
    NotImplementedError, MemoryError, OSError, OverflowError, ZeroDivisionError)}
NUMPY_DTYPES = frozenset({"|b1", "|i1", "|u1", "<i2", "<u2", "<i4", "<u4", "<i8", "<u8",
                          "<f2", "<f4", "<f8"})
TORCH_DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64", "float16", "bfloat16",
                "float32", "float64")
SCALARS = (type(None), bool, int, float, str)


class CodecError(ValueError):
    """A message that is not of the data this channel carries."""


class RemoteError(RuntimeError):
    """The submission's side failed, or answered with what the channel does not carry."""


def _modules():
    import numpy
    import torch
    return numpy, torch


def _encode(value, buffers, depth=0):
    if depth > MAX_DEPTH:
        raise CodecError("nested too deeply")
    numpy, torch = _modules()
    if type(value) in SCALARS:
        return value
    if type(value) is list:
        return [_encode(item, buffers, depth + 1) for item in value]
    if type(value) is tuple:
        return {"$t": [_encode(item, buffers, depth + 1) for item in value]}
    if type(value) is dict:
        return {"$d": [[_encode(key, buffers, depth + 1), _encode(item, buffers, depth + 1)]
                       for key, item in value.items()]}
    if isinstance(value, numpy.generic) and type(value).__module__ == "numpy":
        dtype = value.dtype.str
        if dtype not in NUMPY_DTYPES:
            raise CodecError(f"NumPy scalar of dtype {dtype}")
        return {"$ns": dtype, "v": value.item()}
    if type(value) is numpy.ndarray:
        if value.dtype.kind == "U":
            return {"$nu": list(value.shape), "v": [str(item) for item in value.reshape(-1)]}
        if value.dtype == object:
            return {"$no": list(value.shape),
                    "v": [_encode(item, buffers, depth + 1) for item in value.reshape(-1)]}
        dtype = value.dtype.newbyteorder("<").str if value.dtype.byteorder == ">" else value.dtype.str
        if dtype not in NUMPY_DTYPES:
            raise CodecError(f"NumPy array of dtype {value.dtype.str}")
        buffers.append(numpy.ascontiguousarray(value, dtype=numpy.dtype(dtype)).tobytes())
        return {"$na": dtype, "s": list(value.shape), "b": len(buffers) - 1}
    if type(value) is torch.Tensor:
        dtype = str(value.dtype).removeprefix("torch.")
        if dtype not in TORCH_DTYPES:
            raise CodecError(f"tensor of dtype {dtype}")
        flat = value.detach().to("cpu").contiguous().reshape(-1)
        buffers.append(flat.view(torch.uint8).numpy().tobytes())
        return {"$tt": dtype, "s": list(value.shape), "b": len(buffers) - 1}
    from verl import DataProto
    if type(value) is DataProto:
        batch = None
        if value.batch is not None:
            batch = {"n": [int(n) for n in value.batch.batch_size],
                     "t": [[str(key), _encode(value.batch[key], buffers, depth + 1)]
                           for key in value.batch.keys()]}
        return {"$dp": {"batch": batch,
                        "non_tensor": _encode(dict(value.non_tensor_batch or {}), buffers, depth + 1),
                        "meta": _encode(dict(value.meta_info or {}), buffers, depth + 1)}}
    raise CodecError(f"a value of type {type(value).__module__}.{type(value).__qualname__}")


def _shape(shape):
    if (type(shape) is not list or len(shape) > 8
            or any(type(n) is not int or not 0 <= n <= MAX_MESSAGE_BYTES for n in shape)):
        raise CodecError("invalid shape")
    count = 1
    for n in shape:
        count *= n
    if count > MAX_MESSAGE_BYTES:
        raise CodecError("invalid shape")
    return count


def _buffer(node, buffers, itemsize, count):
    index = node.get("b")
    if type(index) is not int or not 0 <= index < len(buffers):
        raise CodecError("invalid buffer")
    data = buffers[index]
    if len(data) != itemsize * count:
        raise CodecError("buffer size does not match its shape")
    return data


def _decode(node, buffers, depth=0):
    if depth > MAX_DEPTH:
        raise CodecError("nested too deeply")
    if type(node) in SCALARS:
        return node
    if type(node) is list:
        return [_decode(item, buffers, depth + 1) for item in node]
    if type(node) is not dict or len(node) == 0:
        raise CodecError("invalid node")
    numpy, torch = _modules()
    tag = next(iter(node))
    if tag == "$t" and set(node) == {"$t"} and type(node["$t"]) is list:
        return tuple(_decode(item, buffers, depth + 1) for item in node["$t"])
    if tag == "$d" and set(node) == {"$d"} and type(node["$d"]) is list:
        result = {}
        for pair in node["$d"]:
            if type(pair) is not list or len(pair) != 2:
                raise CodecError("invalid dict entry")
            key = _decode(pair[0], buffers, depth + 1)
            if type(key) not in SCALARS and not isinstance(key, (numpy.generic, tuple)):
                raise CodecError("invalid dict key")
            result[key] = _decode(pair[1], buffers, depth + 1)
        return result
    if tag == "$ns" and set(node) == {"$ns", "v"} and node["$ns"] in NUMPY_DTYPES:
        if type(node["v"]) not in (bool, int, float):
            raise CodecError("invalid NumPy scalar")
        return numpy.dtype(node["$ns"]).type(node["v"])
    if tag == "$no" and set(node) == {"$no", "v"} and type(node["v"]) is list:
        count = _shape(node["$no"])
        if count != len(node["v"]):
            raise CodecError("object array size does not match its shape")
        array = numpy.empty(count, dtype=object)
        for index, item in enumerate(node["v"]):
            array[index] = _decode(item, buffers, depth + 1)
        return array.reshape(node["$no"])
    if tag == "$nu" and set(node) == {"$nu", "v"} and type(node["v"]) is list \
            and all(type(item) is str for item in node["v"]):
        if _shape(node["$nu"]) != len(node["v"]):
            raise CodecError("string array size does not match its shape")
        return numpy.array(node["v"], dtype=str).reshape(node["$nu"])
    if tag == "$na" and set(node) == {"$na", "s", "b"} and node["$na"] in NUMPY_DTYPES:
        dtype = numpy.dtype(node["$na"])
        data = _buffer(node, buffers, dtype.itemsize, _shape(node["s"]))
        if dtype.kind == "b" and data.strip(b"\0\1"):
            raise CodecError("a boolean array holds a byte other than 0 or 1")
        return numpy.frombuffer(data, dtype=dtype).reshape(node["s"]).copy()
    if tag == "$tt" and set(node) == {"$tt", "s", "b"} and node["$tt"] in TORCH_DTYPES:
        dtype = getattr(torch, node["$tt"])
        itemsize = torch.empty((), dtype=dtype).element_size()
        data = _buffer(node, buffers, itemsize, _shape(node["s"]))
        if dtype is torch.bool and data.strip(b"\0\1"):
            raise CodecError("a boolean tensor holds a byte other than 0 or 1")
        flat = torch.frombuffer(bytearray(data), dtype=torch.uint8) if data else torch.empty(0, dtype=torch.uint8)
        return flat.view(dtype).reshape(node["s"]).clone()
    if tag == "$dp" and set(node) == {"$dp"} and type(node["$dp"]) is dict \
            and set(node["$dp"]) == {"batch", "non_tensor", "meta"}:
        from tensordict import TensorDict
        from verl import DataProto
        body = node["$dp"]
        non_tensor = _decode(body["non_tensor"], buffers, depth + 1)
        meta = _decode(body["meta"], buffers, depth + 1)
        if type(non_tensor) is not dict or type(meta) is not dict \
                or any(type(k) is not str or type(v) is not numpy.ndarray for k, v in non_tensor.items()):
            raise CodecError("invalid DataProto")
        batch = None
        if body["batch"] is not None:
            spec = body["batch"]
            if (type(spec) is not dict or set(spec) != {"n", "t"} or type(spec["t"]) is not list
                    or _shape(spec["n"]) < 0 or len(spec["n"]) != 1):
                raise CodecError("invalid DataProto batch")
            tensors = {}
            for pair in spec["t"]:
                if type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str or pair[0] in tensors:
                    raise CodecError("invalid DataProto batch")
                tensor = _decode(pair[1], buffers, depth + 1)
                if type(tensor) is not torch.Tensor:
                    raise CodecError("invalid DataProto batch")
                tensors[pair[0]] = tensor
            try:
                batch = TensorDict(tensors, batch_size=spec["n"])
            except Exception as error:  # noqa: BLE001 - any refusal is a malformed message
                raise CodecError("invalid DataProto batch") from error
        try:
            return DataProto(batch=batch, non_tensor_batch=non_tensor, meta_info=meta)
        except Exception as error:  # noqa: BLE001 - DataProto's own consistency checks
            raise CodecError("invalid DataProto") from error
    raise CodecError("invalid node")


def encode(value) -> bytes:
    """The message holding `value`."""
    buffers: list[bytes] = []
    header = json.dumps({"v": _encode(value, buffers), "b": [len(b) for b in buffers]},
                        separators=(",", ":")).encode("utf-8")
    body = struct.pack(">Q", len(header)) + header + b"".join(buffers)
    if len(body) > MAX_MESSAGE_BYTES:
        raise CodecError("message too large")
    return body


def decode(body: bytes):
    """The value of message `body`; CodecError for anything else."""
    if len(body) < 8 or len(body) > MAX_MESSAGE_BYTES:
        raise CodecError("invalid message size")
    (length,) = struct.unpack(">Q", body[:8])
    if length > len(body) - 8:
        raise CodecError("invalid header size")
    try:
        header = json.loads(body[8:8 + length].decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError) as error:
        raise CodecError("invalid header") from error
    if type(header) is not dict or set(header) != {"v", "b"} or type(header["b"]) is not list \
            or any(type(n) is not int or n < 0 for n in header["b"]):
        raise CodecError("invalid header")
    if 8 + length + sum(header["b"]) != len(body):
        raise CodecError("buffer sizes do not match the message")
    buffers, offset = [], 8 + length
    for size in header["b"]:
        buffers.append(body[offset:offset + size])
        offset += size
    try:
        return _decode(header["v"], buffers)
    except CodecError:
        raise
    except Exception as error:  # noqa: BLE001 - whatever a malformed value makes fail
        raise CodecError(f"invalid value: {type(error).__name__}") from error


def _send(sock: socket.socket, body: bytes) -> None:
    sock.sendall(struct.pack(">Q", len(body)) + body)


def _receive_exactly(sock: socket.socket, size: int) -> bytes:
    chunks, left = [], size
    while left:
        chunk = sock.recv(min(left, 1 << 20))
        if not chunk:
            raise ConnectionError("the connection closed mid-message")
        chunks.append(chunk)
        left -= len(chunk)
    return b"".join(chunks)


def _receive(sock: socket.socket) -> bytes:
    (size,) = struct.unpack(">Q", _receive_exactly(sock, 8))
    if size > MAX_MESSAGE_BYTES:
        raise CodecError("message too large")
    return _receive_exactly(sock, size)


# The client, in `main`.

class _Channel:
    """One connection to the submission's server, shared by the process's ContextManagers."""

    def __init__(self, address):
        self.address = address
        self.lock = threading.Lock()
        self.sock = None

    def _connect(self):
        deadline = time.monotonic() + CONNECT_SECONDS
        while True:
            try:
                sock = socket.create_connection(self.address, timeout=10)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RemoteError("the submission's trajectory server did not accept a "
                                      "connection") from None
                time.sleep(1)
        sock.settimeout(CALL_SECONDS)
        self.sock = sock

    def call(self, request: dict):
        with self.lock:
            if self.sock is None:
                self._connect()
            try:
                _send(self.sock, encode(request))
                reply = decode(_receive(self.sock))
            except (OSError, CodecError, struct.error) as error:
                self.sock = None
                raise RemoteError(f"the submission's trajectory server failed: "
                                  f"{type(error).__name__}") from None
        if type(reply) is not dict or set(reply) not in ({"ok"}, {"error"}):
            raise RemoteError("the submission's trajectory server answered out of protocol")
        if "error" in reply:
            error = reply["error"]
            name = error.get("type") if type(error) is dict else None
            message = error.get("message") if type(error) is dict else None
            cls = BUILTIN_ERRORS.get(name, RemoteError)
            raise cls(f"in the submission's code: {str(name)[:64]}: {str(message)[:512]}")
        return reply["ok"]


_CHANNEL = None
_CHANNEL_LOCK = threading.Lock()


def _channel(address=("ctx", PORT)) -> _Channel:
    global _CHANNEL
    with _CHANNEL_LOCK:
        if _CHANNEL is None:
            _CHANNEL = _Channel(address)
        return _CHANNEL


def _require(value, kind, what):
    from verl import DataProto
    expected = DataProto if kind == "DataProto" else list
    if type(value) is not expected:
        raise RemoteError(f"the submission's {what} returned a {type(value).__name__}, not a {kind}")
    return value


class ContextManager:
    """The trainer's stand-in for the submission's ContextManager: same constructor and the
    methods the rollout loop calls, each run by the submission's own class in `ctx`."""

    def __init__(self, config, tokenizer, processor=None, mode: str = "train"):
        from omegaconf import OmegaConf
        if processor is not None:
            raise RemoteError("a processor does not cross to the submission's container")
        self.config = config
        self.tokenizer = tokenizer
        self.mode = mode
        resolved = OmegaConf.to_container(config, resolve=True)
        self._remote = _channel().call({"op": "new", "mode": str(mode), "config": resolved})
        if type(self._remote) is not int:
            raise RemoteError("the submission's trajectory server answered out of protocol")

    def _call(self, method, *args, **kwargs):
        return _channel().call({"op": "call", "id": self._remote, "method": method,
                                "args": list(args), "kwargs": kwargs})

    def get_lm_inputs(self, env_outputs, prepare_for_update):
        return _require(self._call("get_lm_inputs", env_outputs, prepare_for_update),
                        "DataProto", "get_lm_inputs")

    def get_env_inputs(self, lm_outputs):
        return _require(self._call("get_env_inputs", lm_outputs), "list", "get_env_inputs")

    def formulate_rollouts(self, env_outputs):
        return _require(self._call("formulate_rollouts", env_outputs), "DataProto",
                        "formulate_rollouts")


# The server, in `ctx`, which runs the submission's code.

def _error(error: BaseException) -> dict:
    return {"error": {"type": type(error).__name__[:64], "message": str(error)[:512]}}


def serve(port: int) -> None:
    """Serves the submission's ContextManager at `port`, one connection at a time. It listens
    before it imports anything else, so that the judge's start step never waits on the
    submission's imports; a connection waits in the backlog meanwhile, and a failed import is
    each request's answer."""
    listener = socket.create_server(("0.0.0.0", port), backlog=4)
    print(f"ctx_rpc: serving on port {port}", flush=True)
    try:
        from omegaconf import OmegaConf
        from verl.utils import hf_tokenizer
        from ragen.llm_agent.ctx_manager import ContextManager as Submitted
        imported = None
    except BaseException as error:  # noqa: BLE001 - reported to the trainer, which fails
        imported = error
    managers: dict[int, object] = {}
    tokenizers: dict[str, object] = {}
    while True:
        sock, _ = listener.accept()
        with sock:
            while True:
                try:
                    request = decode(_receive(sock))
                except (OSError, CodecError, struct.error):
                    break
                try:
                    if imported is not None:
                        raise imported
                    if type(request) is not dict:
                        raise ValueError("invalid request")
                    if request.get("op") == "new":
                        config = OmegaConf.create(request["config"])
                        OmegaConf.set_struct(config, True)
                        path = str(config.actor_rollout_ref.model.path)
                        if path not in tokenizers:
                            tokenizers[path] = hf_tokenizer(path)
                        manager = Submitted(config, tokenizers[path], mode=request["mode"])
                        managers[len(managers)] = manager
                        reply = {"ok": len(managers) - 1}
                    elif request.get("op") == "call" and request.get("method") in METHODS:
                        method = getattr(managers[request["id"]], request["method"])
                        reply = {"ok": method(*request["args"], **request["kwargs"])}
                    else:
                        raise ValueError("invalid request")
                    body = encode(reply)
                except BaseException as error:  # noqa: BLE001 - every failure is reported
                    body = encode(_error(error))
                try:
                    _send(sock, body)
                except OSError:
                    break


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "serve":
        raise SystemExit("usage: ctx_rpc.py serve PORT")
    serve(int(sys.argv[2]))
