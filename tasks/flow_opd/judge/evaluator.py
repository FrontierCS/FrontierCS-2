"""GPU evaluator for flow_opd; never replace a qualification error with a CPU or synthetic score."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

TASK_DIR = Path(__file__).resolve().parent
# importlib-by-path callers do not automatically add the evaluator directory.
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from judge.policy import SYMBOLS, check_surface
from judge.scoring import QualificationError, TrustedEvaluationFailure

# config.yaml uses JSON syntax, a valid YAML subset.
CONFIG = json.loads((TASK_DIR/'config.yaml').read_text())
PRISTINE = TASK_DIR/'pristine'
# Staged as {in}/judge, where the runtime adapter looks for the guard.
JUDGE_INPUTS = {'transition_checks.py': TASK_DIR/'judge'/'transition_checks.py'}
INSTANCE_ENTRY = TASK_DIR/'judge'/'instance_entry.py'
EVALUATION_ENTRY = 'frontier_evaluation.py'
EVALUATION_REPORT = 'evaluation.json'
ADAPTER = 'adapter_model.safetensors'
EVALUATION_REJECTED = 3
ENTRYPOINT = 'scripts/single_node/sd3_opd_example.sh'
MODEL_TARGETS = ('stable-diffusion-3.5-medium', 'SD3.5M-FlowGRPO-Text')


# The exact private metric schema is part of the evaluator's public API.
BEAT_METRICS = {"ocr_reward"}
FEEDBACK_METRICS = ("dev_eval_reward_ocr", "dev_verified_optimizer_updates")


def checked_result(result):
    score, unbounded, message, metrics = result
    if (type(score) not in (int,float) or not math.isfinite(score) or not 0 <= score <= 100
            or type(unbounded) not in (int,float) or not math.isfinite(unbounded)):
        raise QualificationError('Invalid continuous score.')
    rows = metrics["beat_spec_workload_passes"]
    identifiers = [row["workload"] for row in rows]
    if len(set(identifiers)) != len(identifiers) or any(not isinstance(i, str) or not i for i in identifiers):
        raise QualificationError('Invalid private workload audit.')
    for row in rows:
        if set(row["metrics"]) != BEAT_METRICS or any(type(v) is not bool for v in row["metrics"].values()):
            raise QualificationError('Invalid OCR comparison audit.')
    expected = int(bool(rows) and all(row["metrics"]["ocr_reward"] for row in rows))
    if type(metrics["beats_reference"]) is not int or metrics["beats_reference"] != expected:
        raise QualificationError('Incorrect strict conjunction.')
    if "reference_score" not in metrics or "margin" not in metrics:
        raise QualificationError('Incomplete reference accounting.')
    if any(name not in metrics for name in FEEDBACK_METRICS):
        raise QualificationError('Incomplete development feedback.')
    return score, unbounded, message, metrics


def offline_model_root():
    """Never accept a remote model repository ID."""
    value = os.environ.get('FRONTIER_MODEL_ROOT')
    if not value or not Path(value).is_absolute():
        raise QualificationError('Offline model root is unavailable.')
    try:
        root = Path(value).resolve(strict=True)
        for name in MODEL_TARGETS:
            target = (root/name).resolve(strict=True)
            if not target.is_relative_to(root) or not target.is_dir():
                raise QualificationError('Offline model snapshot is unavailable.')
    except OSError as exc:
        raise QualificationError('Offline model snapshot is unavailable.') from exc
    return root


def instance_inputs(output, profile_path):
    staging = output/'instance-inputs'
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(PRISTINE, staging/'adapter'/'app', symlinks=False)
    (staging/'judge').mkdir()
    for name, path in JUDGE_INPUTS.items():
        shutil.copyfile(path, staging/'judge'/name)
    return {'adapter': staging/'adapter', 'judge': staging/'judge',
            'corpus': Path(json.loads(profile_path.read_text())['dataset']),
            'run-profile.json': profile_path, 'instance_entry.py': INSTANCE_ENTRY}


# Memory is bounded by the runner, not the sandbox.
SANDBOX_DISK_BYTES = 128 << 30
SANDBOX_OUTPUT_BYTES = 256 << 20


def sandbox_options(model_root):
    path = '{in}/adapter/app/frontier_shim' + os.pathsep + os.environ.get('PATH', '/usr/bin:/bin')
    env = {'PATH': path, 'FRONTIER_MODEL_ROOT': str(model_root), 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'WANDB_MODE': 'disabled', 'PYTHONDONTWRITEBYTECODE': '1',
           'FRONTIER_RUNTIME_ADAPTER': '{in}/adapter/app'}
    if 'LD_LIBRARY_PATH' in os.environ:
        env['LD_LIBRARY_PATH'] = os.environ['LD_LIBRARY_PATH']
    return {'env': env, 'read_paths': [str(model_root)], 'devices': ['nvidia'],
            'network': 'loopback', 'unix_sockets': True, 'dev_shm': True,
            'disk_bytes': SANDBOX_DISK_BYTES, 'output_bytes': SANDBOX_OUTPUT_BYTES}


def launch_workload(tree, profile, output, deadline, model_root):
    import pytest
    from judge.shell_workload import ShellWorkloadPlugin, collection_context

    remaining = min(profile['max_runner_seconds'], deadline-time.monotonic())
    if remaining <= 0:
        raise TimeoutError('Total evaluation deadline exhausted.')
    output.mkdir(parents=True, exist_ok=True)
    profile_path = output/'run-profile.json'
    profile_path.write_text(json.dumps(profile))
    workload = ShellWorkloadPlugin(tree, ENTRYPOINT, instance_inputs(output, profile_path),
                                   sandbox_options(model_root), output,
                                   min(deadline, time.monotonic()+remaining))
    with collection_context(tree, output):
        exit_code = pytest.main(
            ['-q', '-s', '-p', 'no:cacheprovider', 'scripts/single_node/sd3_opd_example.sh'],
            plugins=[workload])
    if workload.infrastructure_error is not None:
        raise TrustedEvaluationFailure('isolate_unavailable') from workload.infrastructure_error
    if exit_code == 0 and (workload.executions != 1 or workload.returncode != 0):
        raise RuntimeError('The original upstream entrypoint was not executed.')
    progress_path = output/'progress.json'
    if not progress_path.is_file():
        raise TrustedEvaluationFailure('workload_report_missing')
    if progress_path.stat().st_size > 1024*1024:
        raise ValueError('Oversized result.')
    result = json.loads(progress_path.read_text())
    if exit_code:
        result['complete'] = False
    if result.get('complete') is True:
        result.update(judge_evaluation(profile_path, output, deadline, model_root))
    return result


def result_adapter_sha256(output):
    return json.loads((output/'progress.json').read_text()).get('endpoint_adapter_sha256')


def judge_evaluation(profile_path, output, deadline, model_root):
    """Scores the saved adapter in an instance whose tree is the starter, so no submitted code runs."""
    import isolate
    adapter = output/ADAPTER
    if adapter.is_symlink() or not adapter.is_file():
        return {'complete': False}
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Total evaluation deadline exhausted.')
    try:
        run = isolate.run(
            [sys.executable, '-I', '{work}/'+EVALUATION_ENTRY, '{in}/run-profile.json',
             '{in}/'+ADAPTER, '{out}/'+EVALUATION_REPORT],
            timeout_seconds=remaining, tree=PRISTINE,
            inputs={'run-profile.json': profile_path, ADAPTER: adapter},
            outputs=(EVALUATION_REPORT,), **sandbox_options(model_root))
    except isolate.IsolateError as error:
        raise TrustedEvaluationFailure('isolate_unavailable') from error
    (output/'private-evaluation.log').write_bytes(run.stdout + run.stderr)
    if run.timed_out:
        raise TimeoutError('The judge sampler exceeded the deadline.')
    if run.returncode == EVALUATION_REJECTED and run.limit is None:
        return {'complete': False}
    report = run.outputs.get(EVALUATION_REPORT)
    if not run.ok or report is None:
        raise TrustedEvaluationFailure('judge_sampler_failed')
    report = json.loads(report)
    if report['adapter_sha256'] != result_adapter_sha256(output):
        return {'complete': False}
    return {'ocr_rewards': report['ocr_rewards'],
            'initial_evaluation_latent_sha256': report['initial_latent_sha256'],
            'evaluation_image_sha256': report['image_sha256'],
            'evaluated_adapter_sha256': report['adapter_sha256'],
            'endpoint_sampler': 'judge'}


def qualification():
    q = json.loads((TASK_DIR/'judge/qualification.json').read_text())
    if q.get('status')!='qualified':
        raise QualificationError('GPU runtime qualification is incomplete.')
    required = ('profile','suite_manifest','reference_cache','measured_reference_scores',
                'peak_gpu_memory_mb','measured_runner_seconds')
    if any(q.get(k) is None for k in required) or q.get('reference_repetitions',0)<1:
        raise QualificationError('Qualification evidence incomplete.')
    # Baseline and solver evidence cannot gate the reference runs that measure them.
    if not q.get('development_quota_qualified'):
        raise QualificationError('Resource qualification incomplete.')
    if CONFIG['evaluation']['max_dev_submissions']<1:
        raise QualificationError('Development quota is not qualified.')
    return q


def prepare():
    try:
        qualification()
    except QualificationError:
        return {'ready':False, 'status':'pending_authorized_gpu_qualification',
                'authoritative':False}
    return {'ready':True, 'status':'qualified'}


def check_tree(tree, pristine, changes):
    """Shared-verifier hook: only the two computational bodies may change; changed files are UTF-8."""
    tree, pristine = Path(tree), Path(pristine)
    undecodable = []
    for change in changes:
        if change.status == 'D':
            continue
        try:
            (tree/change.path).read_bytes().decode('utf-8')
        except UnicodeDecodeError:
            undecodable.append(change.path)
    if undecodable:
        return 'malformed', undecodable
    # A broken trusted scaffold must not be attributed to the candidate.
    check_surface(pristine, pristine)
    try:
        check_surface(tree, pristine)
    except (ValueError, SyntaxError, OSError):
        return 'out_of_scope', [path for path in SYMBOLS
                                if any(c.path == path for c in changes)] or sorted(SYMBOLS)
    return None


def evaluate(tree: str) -> tuple[float,float,str,dict]:
    final = os.environ.get('FRONTIER_SUBMISSION_ROLE')=='final'
    deadline = time.monotonic()+CONFIG['runtime']['timeout_seconds']
    try:
        q = qualification()
        from judge.runner import run_evaluation
        model_root = offline_model_root()
        runs = run_evaluation(Path(tree), q, final=final,
                              deadline=deadline, model_root=model_root)
        try:
            profile, output = next(runs)
            while True:
                try:
                    measured = launch_workload(Path(tree), profile, output,
                                               deadline, model_root)
                except (TimeoutError, ValueError, RuntimeError) as exc:
                    profile, output = runs.throw(exc)
                else:
                    profile, output = runs.send(measured)
        except StopIteration as completed:
            return checked_result(completed.value)
        finally:
            runs.close()
    except TrustedEvaluationFailure:
        raise
    except QualificationError as error:
        raise TrustedEvaluationFailure('reference_or_qualification_invalid') from error
    except Exception as error:
        raise TrustedEvaluationFailure('trusted_runtime_unclassified') from error
