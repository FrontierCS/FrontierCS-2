"""CPU-only: one HTTP error response of the candidate server costs that case alone, r_i = 1/8.

    uv run --no-project --with openai==3.13.0 python -m unittest discover -s tests -v

(run from the task directory; the SWE correctness test also needs `--with swebench==4.1.0`, the
judge's pinned harness, and is skipped without it). A train BFCL group of eight conversations and a train SWE record
run through the real episode loops and the judges' ModelClient trace, the verifier's terminal
classification, the candidate projections and the fixed-target scorer with the pinned targets.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

TASK = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(TASK / 'judge'), str(TASK / 'verifier')]

import httpx2 as httpx  # noqa: E402  (openai 3.x transport)
import openai  # noqa: E402

from batch_coordinator import ModelClient, PreparedGroup, _compact_record_trace  # noqa: E402
from batch_measurements import project_complete_batch as project_swe_candidate  # noqa: E402
from correctness_phase import correctness_requests  # noqa: E402
from cpu_batch_measurements import expected_input_digest, project_complete_batch  # noqa: E402
from fixed_target_release import load_release  # noqa: E402
from fixed_targets import evaluate_fixed  # noqa: E402
from instance_manifest import expected_groups  # noqa: E402
from relay_client import remote_terminal_classification  # noqa: E402
from serving_eval import agent_runner, bfcl  # noqa: E402
from serving_eval.settings import EpisodeSettings  # noqa: E402

REQUEST = httpx.Request('POST', 'http://candidate/v1/chat/completions')
PATCH = 'diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n'


def status_error(status, message):
    response = httpx.Response(status, request=REQUEST, json={
        'object': 'error', 'message': message, 'type': 'InternalServerError', 'param': None,
        'code': status})
    return openai.OpenAI(api_key='EMPTY', base_url='http://candidate/v1')._make_status_error_from_response(response)


class Completions:
    """Answers each conversation's first request with `answer`, or raises `failure`."""

    def __init__(self, answer, failure=None, tool_turns=0):
        self.answer, self.failure, self.tool_turns, self.calls = answer, failure, tool_turns, 0

    def create(self, **_):
        self.calls += 1
        if self.failure is not None and self.calls > self.tool_turns:
            raise self.failure
        content = '```bash\necho edit\n```' if self.calls <= self.tool_turns else self.answer
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], model_dump=lambda: {'ok': True})


def client(completions):
    trace = []
    model = ModelClient.__new__(ModelClient)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    model.api_status_error, model.trace = openai.APIStatusError, trace
    model.chat = SimpleNamespace(completions=model)
    return model, trace


def relay(record):
    """The record as the relay receives it."""
    _compact_record_trace(record)
    return json.loads(json.dumps(record))


def bfcl_record(instance, answer, failure=None):
    model, trace = client(Completions(answer, failure))
    outcome = bfcl.run_memory_instance(instance, client=model, settings=EpisodeSettings(),
                                       tool_trace=trace)
    return relay({'instance_id': instance['id'], 'trace': trace, 'episode': asdict(outcome),
                  'requires_error_attribution': any('error_origin' in event for event in trace)})


class Testbed:
    def __init__(self, patch):
        self.patch = patch

    def run(self, command, *, timeout):
        return 0, ''

    def read_patch(self):
        return self.patch


def swe_record(ident, failure, patch):
    model, trace = client(Completions('', failure, tool_turns=1))
    outcome = agent_runner.run_instance({'instance_id': ident, 'problem_statement': 'bug'},
                                        client=model, prepared_testbed=Testbed(patch),
                                        settings=EpisodeSettings())
    return relay({'instance_id': ident, 'trace': trace, 'episode': asdict(outcome),
                  'patch_sha256': 'sha256:' + hashlib.sha256(outcome.patch.encode()).hexdigest(),
                  'requires_error_attribution': any('error_origin' in event for event in trace)})


def group(workload):
    beds = ()
    if workload == 'swe':
        beds = tuple(SimpleNamespace(instance_id=ident) for ident in expected_groups('train')['swe/public'])
    return PreparedGroup('op', 'op', 'op', 'train', workload, 'public', 'http://main:8000/v1',
                         'sha256:' + '0' * 64, beds)


def batch(prepared, rows):
    ids = expected_groups('train')[prepared.workload + '/public']
    return {'schema': 'frontier.vllm-local-batch/v1', 'identity': prepared.identity(),
            'mode': 'train', 'group': prepared.workload + '/public',
            'model_source_digest': prepared.model_source_digest,
            'input_digest': expected_input_digest(prepared), 'calibration_only': False,
            'jps': {'swe': 0.5, 'bfcl': 1.0}[prepared.workload],
            'arrival_seed': {'swe': 20260604, 'bfcl': 20260605}[prepared.workload],
            'expected_instances': len(ids), 'episodes': rows}


class HttpErrorCostsOneCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads((TASK / 'verifier/runtime-config.json').read_text())
        cls.targets = load_release(TASK / 'verifier', config)
        cls.ids = expected_groups('train')['bfcl/public']
        cls.instances = bfcl.load_memory_instances(cls.ids)
        cls.answers = bfcl.load_memory_answers(cls.ids)
        cls.failed = cls.ids[3]
        cls.rows = []
        for instance in cls.instances:
            failure = status_error(500, 'engine dead') if instance['id'] == cls.failed else None
            cls.rows.append(bfcl_record(instance, cls.answers[instance['id']][0], failure))

    def test_classified_as_complete_case(self):
        for row in self.rows:
            boundary, failed = remote_terminal_classification('batch', 'bfcl/public', row, 'candidate')
            self.assertFalse(failed, row['instance_id'])
        row = self.rows[self.ids.index(self.failed)]
        self.assertEqual(row['episode']['exit_status'], 'api_error')
        self.assertEqual([event['error_origin'] for event in row['trace'] if 'error_origin' in event],
                         ['model_api_response'])
        # The fixed vanilla and reference captures keep their existing boundary.
        boundary, failed = remote_terminal_classification('batch', 'bfcl/public', row, 'reference')
        self.assertTrue(failed)
        self.assertEqual(boundary.kind, 'candidate_service')

    def test_projection_and_score(self):
        prepared = group('bfcl')
        observed = project_complete_batch(batch(prepared, self.rows), prepared, variant='candidate')
        by_id = {row.instance_id: row for row in observed}
        self.assertEqual(by_id[self.failed].execution, 'candidate_error')
        self.assertIs(by_id[self.failed].correct, False)
        self.assertTrue(all(row.execution == 'complete' and row.correct
                            for ident, row in by_id.items() if ident != self.failed))
        # A completed SWE group, so that the scorer sees both workloads.
        swe_ids = expected_groups('train')['swe/public']
        swe_targets = self.targets['phases']['train']['swe/public']['vanilla']['latency_seconds']
        from reference_verdict import InstanceObservation
        swe = [InstanceObservation(ident, swe_targets[ident] / 2, False) for ident in swe_ids]
        result = evaluate_fixed({'swe/public': swe, 'bfcl/public': observed}, self.targets, mode='train')
        self.assertEqual(result['runtime_errors'], {})
        bfcl_part = result['continuous']['bfcl']
        self.assertEqual(bfcl_part['groups']['public']['unusable'], {self.failed: 'api_error'})
        vanilla = self.targets['phases']['train']['bfcl/public']['vanilla']['latency_seconds']
        latency = {row.instance_id: row.latency_seconds for row in observed}
        logs = [math.log(1 / 8) if ident == self.failed else math.log(vanilla[ident] / latency[ident])
                for ident in self.ids]
        self.assertAlmostEqual(bfcl_part['speedup'], math.exp(sum(logs) / len(logs)))
        self.assertGreater(bfcl_part['score'], 0)
        self.assertGreater(result['score'], 0.8 * result['continuous']['swe']['score'])
        verdict = result['reference_verdict']['groups']['bfcl/public']
        self.assertFalse(verdict['pass'])
        self.assertEqual(verdict['unusable_instances'], [self.failed])

    @unittest.skipUnless(importlib.util.find_spec('swebench'), 'needs the SWE correctness harness')
    def test_swe_http_error_record_reaches_correctness(self):
        # With no edits yet, or a partial patch: a complete record, one correctness request each
        # (its correctness is forced false by the projection).
        prepared = group('swe')
        swe_ids = expected_groups('train')['swe/public']
        for patch in ('', PATCH):
            with self.subTest(patch=bool(patch)):
                rows = [swe_record(ident, status_error(502, 'bad gateway') if index == 1 else None, patch)
                        for index, ident in enumerate(swe_ids)]
                failed = rows[1]
                self.assertEqual(failed['episode']['exit_status'], 'api_error')
                boundary, is_failed = remote_terminal_classification('batch', 'swe/public', failed, 'candidate')
                self.assertFalse(is_failed)
                _, requests = correctness_requests(batch(prepared, rows), prepared, variant='candidate',
                                                   calibration=False, request_bytes=1 << 26)
                self.assertEqual(set(requests), set(swe_ids))
                self.assertEqual(requests[swe_ids[1]]['candidate_patch'], patch)


    def test_swe_http_error_is_one_eighth_when_correctness_fails(self):
        # The candidate SWE projection: a case whose correctness check failed keeps its measured
        # time, except one that ended on an HTTP error, which stays a candidate error (1/8).
        prepared = group('swe')
        swe_ids = expected_groups('train')['swe/public']
        rows = [swe_record(ident, status_error(500, 'engine dead') if index == 1 else None, '')
                for index, ident in enumerate(swe_ids)]
        observed = project_swe_candidate(batch(prepared, rows), prepared, swe_receipts={},
                                         variant='candidate', model_case_failures=frozenset(swe_ids))
        by_id = {row.instance_id: row for row in observed}
        self.assertEqual((by_id[swe_ids[1]].execution, by_id[swe_ids[1]].latency_seconds),
                         ('candidate_error', None))
        for ident in swe_ids[:1] + swe_ids[2:]:
            self.assertEqual(by_id[ident].latency_seconds, rows[swe_ids.index(ident)]['episode']['latency_seconds'])


    def test_bfcl_http_error_is_one_eighth_as_a_model_case_failure(self):
        # The verifier's projection, if the case also arrives as a model case failure.
        prepared = group('bfcl')
        observed = project_complete_batch(batch(prepared, self.rows), prepared, variant='candidate',
                                          model_case_failures=frozenset({self.failed}))
        row = next(row for row in observed if row.instance_id == self.failed)
        self.assertEqual((row.execution, row.latency_seconds), ('candidate_error', None))

    def test_overflow_with_partial_patch_is_not_a_server_error(self):
        # The context-window refusal with a partial patch stays an ordinary case (its measured
        # time, correctness from its patch), not a candidate HTTP error.
        overflow = status_error(400, "This model's maximum context length is 32768 tokens.")
        overflow.__class__ = openai.BadRequestError
        record = swe_record(expected_groups('train')['swe/public'][0], overflow, PATCH)
        self.assertEqual(record['episode']['exit_status'], 'limit_with_patch')
        from cpu_batch_measurements import is_candidate_model_error
        self.assertFalse(is_candidate_model_error(record, record['instance_id'], 'swe'))

if __name__ == '__main__':
    unittest.main()
