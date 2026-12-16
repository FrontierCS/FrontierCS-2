"""The shared FrontierCS2 Verifier, which runs every task's judge.

A task's judge/evaluator.py provides:

    evaluate(tree) -> (score, score_unbounded, message, metrics)
        `tree` is the pristine starter with only the submission's allowed files overlaid.
        A rejection only a build or run can find returns
        (0.0, 0.0, reason, {"rejected": <category>}).
    check_tree(tree, pristine, changes) -> None | (category, paths)      optional
        Task rules the edit-scope rules cannot express. Returns one of
        edit_scope.CATEGORIES to reject.

A rejection by edit_scope or check_tree is a scored zero, and evaluate() does not run.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
import traceback
from contextlib import contextmanager
from functools import wraps
from pathlib import Path, PurePosixPath
from typing import Any

from beat_spec_feedback import private_metrics as beat_spec_private_metrics
from beat_spec_feedback import public_metrics as beat_spec_public_metrics

# Imported before task code runs, which could shadow it.
try:
    import zstandard as _zstandard
except ImportError:  # pragma: no cover
    _zstandard = None

RESULT_SCHEMA_HINT = "frontier.verifier-result/v1"
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
MAX_PAYLOAD_MEMBERS = 4096
MAX_MESSAGE_CHARS = 4096
MAX_PRIVATE_METRICS_BYTES = 16 * 1024
MAX_PRIVATE_EXCEPTION_BYTES = 8192
MAX_PRIVATE_EXECUTION_BYTES = 128 * 1024
CHUNK = 1024 * 1024


class VerifierFailure(Exception):
    def __init__(
        self, code: str, message: str, *, private_evidence: dict | None = None
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self._failure_evidence_written = False
        self.private_evidence = private_evidence


# Task code must never see a credential-shaped platform variable.
_CREDENTIAL_NAME = re.compile(
    r"FRONTIER_[A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|PRIVATE_KEY|API_KEY)"
)
_PR_SET_DUMPABLE = 4


def scrub_credentials() -> None:
    """Remove FRONTIER_* credentials before task code runs.

    Popping is not enough: a process of the same uid, such as a binary the judge spawns, can
    read the initial block through /proc/<pid>/environ or /proc/<pid>/mem while this process is
    dumpable. So the entries are also zeroed there and the process is made non-dumpable."""
    names = [name for name in os.environ if _CREDENTIAL_NAME.fullmatch(name)]
    for name in names:
        os.environ.pop(name)
    _wipe_initial_environment(names)
    _make_undumpable()


def _wipe_initial_environment(names: list[str]) -> None:
    """Safe only after os.environ.pop, because unsetenv dropped libc's pointers."""
    if not names:
        return
    try:
        fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
        start, end = (
            int(fields[47]),
            int(fields[48]),
        )  # proc(5) stat fields 50, 51: env_start, env_end
        block = ctypes.string_at(start, end - start)
    except (OSError, ValueError, IndexError) as error:
        raise VerifierFailure(
            "verifier_configuration_error",
            "the Verifier could not protect its credentials",
        ) from error
    offset = 0
    for entry in block.split(b"\0"):
        if entry.split(b"=", 1)[0].decode("ascii", "replace") in names:
            ctypes.memset(start + offset, 0, len(entry))
        offset += len(entry) + 1


def _make_undumpable() -> None:
    if ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise VerifierFailure(
            "verifier_configuration_error",
            "the Verifier could not protect its credentials",
        )


def _required_path(name: str) -> Path:
    value = os.environ.get(name, "")
    if not value or not value.startswith("/"):
        raise VerifierFailure(
            "verifier_configuration_error", f"{name} must be an absolute path"
        )
    return Path(value)


def _mode() -> str:
    value = os.environ.get("FRONTIER_VERIFICATION_MODE", "")
    if value not in ("train", "eval"):
        raise VerifierFailure(
            "verifier_configuration_error",
            "FRONTIER_VERIFICATION_MODE must be train or eval",
        )
    return value


def _safe_member(member: tarfile.TarInfo) -> PurePosixPath:
    name = member.name
    if "\\" in name or "\x00" in name or name.startswith("/"):
        raise VerifierFailure(
            "invalid_submission", "payload member path is not relative"
        )
    path = PurePosixPath(name)
    if any(part in ("", ".", "..") for part in path.parts):
        raise VerifierFailure(
            "invalid_submission", "payload member path escapes the archive"
        )
    if not (member.isfile() or member.isdir()):
        raise VerifierFailure(
            "invalid_submission", "payload contains a link, device or FIFO member"
        )
    return path


def extract_payload(payload: Path, destination: Path) -> None:
    try:
        size = payload.stat().st_size
    except OSError as error:
        raise VerifierFailure(
            "invalid_submission", "payload is not readable"
        ) from error
    if not 0 < size <= MAX_PAYLOAD_BYTES:
        raise VerifierFailure(
            "invalid_submission", f"payload must be 1..={MAX_PAYLOAD_BYTES} bytes"
        )
    destination.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    try:
        with tarfile.open(payload, mode="r:") as archive:
            members = []
            for member in archive:
                relative = _safe_member(member)
                if str(relative) in seen:
                    raise VerifierFailure(
                        "invalid_submission", "payload contains duplicate member paths"
                    )
                seen.add(str(relative))
                members.append(member)
                if len(members) > MAX_PAYLOAD_MEMBERS:
                    raise VerifierFailure(
                        "invalid_submission", "payload has too many members"
                    )
            archive.extractall(destination, members=members, filter="tar")
    except tarfile.TarError as error:
        raise VerifierFailure(
            "invalid_submission", "payload is not an uncompressed POSIX tar"
        ) from error


def entrypoint_path(root: Path, entrypoint: str) -> Path:
    candidate = (root / entrypoint).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise VerifierFailure(
            "invalid_submission", "submission entrypoint escapes the payload root"
        ) from error
    if not candidate.is_file() or candidate.is_symlink():
        raise VerifierFailure(
            "invalid_submission",
            f"payload does not contain a regular file at {entrypoint}",
        )
    return candidate


def load_edit_scope(bundle: Path):
    # Beside this file in the image; in shared/lib in the repository.
    here = Path(__file__).resolve().parent
    for directory in (here, here.parent / "lib"):
        if (directory / "edit_scope.py").is_file():
            sys.path.insert(0, str(directory))
            break
    import edit_scope

    try:
        config = json.loads((bundle / "config.yaml").read_text(encoding="utf-8"))
        rules = edit_scope.Rules.from_mapping(config["edit_scope"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise VerifierFailure(
            "verifier_configuration_error",
            "the task's edit-scope rules are missing or invalid",
        ) from error
    if not (bundle / "pristine").is_dir():
        raise VerifierFailure(
            "verifier_configuration_error", "the task bundle has no pristine/"
        )
    return edit_scope, rules


def evaluation_limits(bundle: Path) -> tuple[list[str], int]:
    try:
        config = json.loads((bundle / "config.yaml").read_text(encoding="utf-8"))
        visible = config["evaluation"]["solver_visible_metrics"]
        cap = config["evaluation"]["max_metrics_bytes"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise VerifierFailure(
            "verifier_configuration_error", "the task's evaluation limits are missing"
        ) from error
    if not isinstance(visible, list) or not all(
        isinstance(name, str) for name in visible
    ):
        raise VerifierFailure(
            "verifier_configuration_error",
            "the task's solver-visible metrics are invalid",
        )
    if type(cap) is not int or cap <= 0:
        raise VerifierFailure(
            "verifier_configuration_error", "the task's max_metrics_bytes is invalid"
        )
    return visible, cap


def stage_task(bundle: Path, scratch: Path) -> Path:
    """Copy the read-only bundle, because evaluators build inside their own directory."""
    if not (bundle / "evaluator.py").is_file():
        raise VerifierFailure(
            "verifier_configuration_error",
            f"task bundle at {bundle} has no evaluator.py",
        )
    task_dir = scratch / "task"
    shutil.copytree(bundle, task_dir, symlinks=True)
    for path in (task_dir, *task_dir.rglob("*")):
        try:
            path.chmod(path.stat().st_mode | 0o200)
        except OSError:
            continue
    return task_dir


def load_evaluator(task_dir: Path):
    spec = importlib.util.spec_from_file_location(
        f"frontier_task_evaluator_{os.getpid()}", task_dir / "evaluator.py"
    )
    if spec is None or spec.loader is None:
        raise VerifierFailure(
            "verifier_configuration_error", "evaluator.py is not importable"
        )
    module = importlib.util.module_from_spec(spec)

    @contextmanager
    def import_context():
        # Also around each call: sibling imports and dataclasses may resolve only when it runs.
        previous_module = sys.modules.get(spec.name)
        previous_path = sys.path[:]
        sys.modules[spec.name] = module
        sys.path.insert(0, str(task_dir))
        try:
            yield
        finally:
            sys.path[:] = previous_path
            if previous_module is None:
                sys.modules.pop(spec.name, None)
            else:
                sys.modules[spec.name] = previous_module

    try:
        with import_context():
            spec.loader.exec_module(module)
    except Exception as error:
        raise VerifierFailure(
            "verifier_configuration_error",
            f"evaluator.py failed to import: {type(error).__name__}",
        ) from error
    evaluate = getattr(module, "evaluate", None)
    if not callable(evaluate):
        raise VerifierFailure(
            "verifier_configuration_error", "evaluator.py does not expose evaluate()"
        )
    check_tree = getattr(module, "check_tree", None)
    if check_tree is not None and not callable(check_tree):
        raise VerifierFailure(
            "verifier_configuration_error", "check_tree is not callable"
        )

    def in_context(function):
        if function is None:
            return None

        @wraps(function)
        def wrapped(*args, **kwargs):
            with import_context():
                return function(*args, **kwargs)

        return wrapped

    return in_context(evaluate), in_context(check_tree)


def _bounded(
    value: Any, depth: int = 0, *, max_string_chars: int = MAX_MESSAGE_CHARS
) -> Any:
    if depth > 64:
        raise VerifierFailure(
            "invalid_evaluator_result", "metrics are nested too deeply"
        )
    if value is None or isinstance(value, (bool, str)):
        return value[:max_string_chars] if isinstance(value, str) else value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise VerifierFailure(
                "invalid_evaluator_result", "metrics contain a non-finite number"
            )
        return value
    if isinstance(value, dict):
        return {
            str(key)[:256]: _bounded(item, depth + 1, max_string_chars=max_string_chars)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _bounded(item, depth + 1, max_string_chars=max_string_chars)
            for item in value
        ]
    raise VerifierFailure(
        "invalid_evaluator_result", "metrics contain an unsupported value"
    )


def run_evaluator(
    evaluate, tree: Path, mode: str, *, max_metrics_bytes: int
) -> tuple[float, float, str, dict]:
    # Evaluators test `FRONTIER_SUBMISSION_ROLE == "final"`; passing "eval" through would
    # grade every task on its development suite.
    previous = os.environ.get("FRONTIER_SUBMISSION_ROLE")
    os.environ["FRONTIER_SUBMISSION_ROLE"] = (
        "final" if mode == "eval" else "development"
    )
    try:
        result = evaluate(str(tree))
    except Exception as error:
        gpu = sys.modules.get("fcs2_verifier_gpu")
        if gpu is not None and isinstance(error, gpu.VerifierGpuError):
            # The platform failed, not the submission: unscored.
            raise VerifierFailure(
                "verifier_gpu_error",
                "Verifier GPU sandbox run failed",
                private_evidence={
                    "verifier_gpu": error.private_evidence
                    or {"failure": type(error).__name__[:256]}
                },
            ) from error
        execution = getattr(error, "private_execution_evidence", None)
        if execution is not None:
            execution = _bounded(
                execution, max_string_chars=MAX_PRIVATE_EXECUTION_BYTES
            )
            body = json.dumps(execution, allow_nan=False, sort_keys=True).encode(
                "utf-8"
            )
            if (
                not isinstance(execution, dict)
                or len(body) > MAX_PRIVATE_EXECUTION_BYTES
            ):
                raise VerifierFailure(
                    "invalid_evaluator_result",
                    "private execution evidence exceeds its contract",
                ) from error
            raise VerifierFailure(
                "invalid_execution_evidence",
                "the task did not establish valid numerical execution",
                private_evidence={"private_execution": execution},
            ) from error
        # The public result keeps only the exception class.
        tail = bytearray()
        diagnostic = traceback.TracebackException.from_exception(
            error, limit=8, capture_locals=False
        )
        for part in diagnostic.format(chain=True):
            tail.extend(part.encode("utf-8", errors="replace"))
            del tail[:-MAX_PRIVATE_EXCEPTION_BYTES]
        private_tail = tail.decode("utf-8", errors="ignore")
        print(
            "frontier-verifier private evaluator exception tail:\n" + private_tail,
            file=sys.stderr,
            flush=True,
        )
        raise VerifierFailure(
            "evaluator_error",
            f"the task evaluator raised {type(error).__name__}",
            private_evidence={
                "evaluator_exception": {
                    "exception_type": type(error).__name__[:256],
                    "traceback_tail": private_tail,
                }
            },
        ) from error
    finally:
        if previous is None:
            os.environ.pop("FRONTIER_SUBMISSION_ROLE", None)
        else:
            os.environ["FRONTIER_SUBMISSION_ROLE"] = previous

    if not isinstance(result, tuple) or len(result) != 4:
        raise VerifierFailure(
            "invalid_evaluator_result", "the task evaluator did not return a 4-tuple"
        )
    score, unbounded, message, metrics = result
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(float(score))
        or float(score) < 0
    ):
        raise VerifierFailure(
            "invalid_evaluator_result", "raw_score must be a finite non-negative number"
        )
    if (
        isinstance(unbounded, bool)
        or not isinstance(unbounded, (int, float))
        or not math.isfinite(float(unbounded))
    ):
        raise VerifierFailure(
            "invalid_evaluator_result", "the unbounded score is not finite"
        )
    if not isinstance(message, str):
        raise VerifierFailure(
            "invalid_evaluator_result", "the evaluator message is not a string"
        )
    bounded = _bounded(metrics if isinstance(metrics, dict) else {})
    try:
        metrics_size = len(json.dumps(bounded, sort_keys=True).encode("utf-8"))
    except ValueError as error:
        # Huge integers fail JSON encoding. Never echo evaluator values in eval mode.
        if mode != "eval":
            raise
        raise VerifierFailure(
            "invalid_evaluator_result", "metrics cannot be serialized"
        ) from error
    if metrics_size > max_metrics_bytes:
        raise VerifierFailure(
            "invalid_evaluator_result", "metrics exceed the evidence limit"
        )
    return float(score), float(unbounded), message[:MAX_MESSAGE_CHARS], bounded


def _json_bytes(payload: dict) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _private_metrics(metrics: dict) -> dict | None:
    try:
        result = beat_spec_private_metrics(metrics)
    except ValueError as error:
        # The error can name private workloads.
        raise VerifierFailure(
            "invalid_evaluator_result", "invalid private beat-spec metrics"
        ) from error
    if result is not None:
        progress = result["beat_spec_progress"]
        for name in sorted(progress, reverse=True):
            if len(_json_bytes(result)) <= MAX_PRIVATE_METRICS_BYTES:
                break
            del progress[name]
    return result


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = _json_bytes(payload)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(body)
    temporary.replace(path)


def write_evidence(path: Path, entries: dict[str, bytes]) -> None:
    """A deterministic zstd-compressed tar, so evidence of two runs can be compared."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name in sorted(entries):
            info = tarfile.TarInfo(name)
            info.size = len(entries[name])
            info.mtime = 0
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            archive.addfile(info, io.BytesIO(entries[name]))
    raw = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    if _zstandard is None:
        raise VerifierFailure(
            "verifier_configuration_error",
            "the verifier image must provide the `zstandard` package to write "
            "evidence.tar.zst",
        )
    body = _zstandard.ZstdCompressor(level=10).compress(raw)
    path.write_bytes(body)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(CHUNK):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _write_rejection(
    rejection,
    edit_scope,
    metrics: dict,
    *,
    mode: str,
    payload: Path,
    dataset: Path,
    started: float,
    result_path: Path,
    evidence_path: Path,
) -> dict:
    category, paths = rejection
    shown = (
        f" ({', '.join(paths[:5])}{', ...' if len(paths) > 5 else ''})" if paths else ""
    )
    message = edit_scope.CATEGORIES[category] + shown
    write_evidence(
        evidence_path,
        {
            "metrics.json": json.dumps(
                {
                    "mode": mode,
                    "raw_score": 0.0,
                    "score_unbounded": 0.0,
                    "message": message,
                    "rejection": {"category": category, "paths": list(paths)},
                    "edit_scope": metrics,
                    "payload_sha256": sha256_file(payload),
                    "dataset_sha256": sha256_file(dataset)
                    if dataset.is_file()
                    else None,
                    "elapsed_seconds": round(time.time() - started, 3),
                },
                indent=2,
                sort_keys=True,
            ).encode("utf-8")
        },
    )
    result = {
        "status": "passed",
        "raw_score": 0.0,
        "summary": message[:MAX_MESSAGE_CHARS],
        "metrics": {"score_unbounded": 0.0, "rejected": category},
    }
    if mode == "eval":
        result["private_metrics"] = {"beats_reference": 0, "rejected": category}
    write_json(result_path, result)
    return result


def verify(
    *,
    bundle: Path,
    entrypoint: str,
    payload: Path,
    dataset: Path,
    mode: str,
    result_path: Path,
    evidence_path: Path,
) -> dict:
    started = time.time()
    configured_scratch = os.environ.get("FRONTIER_VERIFIER_SCRATCH", "")
    scratch_parent = (
        configured_scratch
        if configured_scratch
        else "/frontier"
        if os.access("/frontier", os.W_OK)
        else None
    )
    scratch = Path(tempfile.mkdtemp(prefix="frontier-verify-", dir=scratch_parent))
    # A sandbox's /tmp may be read-only.
    for name, subdir in (
        ("TMPDIR", "tmp"),
        ("TMP", "tmp"),
        ("TEMP", "tmp"),
        ("HOME", "home"),
        ("XDG_CACHE_HOME", "home/.cache"),
    ):
        (scratch / subdir).mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(scratch / subdir)
    try:
        extracted = scratch / "payload"
        extract_payload(payload, extracted)
        patch = entrypoint_path(extracted, entrypoint).read_bytes()
        edit_scope, rules = load_edit_scope(bundle)
        visible, max_metrics_bytes = evaluation_limits(bundle)
        task_dir = stage_task(bundle, scratch)
        evaluate, check_tree = load_evaluator(task_dir)

        scope = edit_scope.check(patch, task_dir / "pristine", rules)
        try:
            rejection = None
            if not scope.ok:
                rejection = (scope.category, scope.paths)
            elif check_tree is not None:
                try:
                    verdict = check_tree(
                        str(scope.tree), str(task_dir / "pristine"), list(scope.changes)
                    )
                except Exception as error:
                    raise VerifierFailure(
                        "invalid_evaluator_result",
                        f"check_tree raised {type(error).__name__}",
                    ) from error
                if verdict is not None:
                    category, paths = verdict
                    if category not in edit_scope.CATEGORIES or not isinstance(
                        paths, (list, tuple)
                    ):
                        raise VerifierFailure(
                            "invalid_evaluator_result",
                            "check_tree must return (category, paths) or None",
                        )
                    rejection = (category, tuple(str(p) for p in paths))
            if rejection is not None:
                return _write_rejection(
                    rejection,
                    edit_scope,
                    scope.metrics,
                    mode=mode,
                    payload=payload,
                    dataset=dataset,
                    started=started,
                    result_path=result_path,
                    evidence_path=evidence_path,
                )
            score, unbounded, message, metrics = run_evaluator(
                evaluate, scope.tree, mode, max_metrics_bytes=max_metrics_bytes
            )
            if "rejected" in metrics:
                category = metrics["rejected"]
                if (
                    set(metrics) != {"rejected"}
                    or score != 0.0
                    or unbounded != 0.0
                    or category not in edit_scope.CATEGORIES
                ):
                    raise VerifierFailure(
                        "invalid_evaluator_result",
                        "a rejection is a scored zero whose only metric is a "
                        "shared category",
                    )
                paths = tuple(c.path for c in scope.changes)
                return _write_rejection(
                    (category, paths),
                    edit_scope,
                    scope.metrics,
                    mode=mode,
                    payload=payload,
                    dataset=dataset,
                    started=started,
                    result_path=result_path,
                    evidence_path=evidence_path,
                )
        except VerifierFailure as failure:
            private_evidence = failure.private_evidence
            if private_evidence is None:
                # Never serialize the rejected result's untrusted values.
                private_evidence = {"evaluator_validation": {"code": failure.code}}
            write_evidence(
                evidence_path,
                {
                    "metrics.json": json.dumps(
                        {
                            "mode": mode,
                            "execution_valid": False,
                            "metrics": private_evidence,
                            "payload_sha256": sha256_file(payload),
                            "dataset_sha256": sha256_file(dataset)
                            if dataset.is_file()
                            else None,
                            "elapsed_seconds": round(time.time() - started, 3),
                        },
                        allow_nan=False,
                        sort_keys=True,
                    ).encode("utf-8")
                },
            )
            if failure.private_evidence is None:
                failure._failure_evidence_written = True
                raise
            message = failure.message[:MAX_MESSAGE_CHARS]
            result = {
                "status": "failed",
                "summary": message,
                "metrics": {},
                "failure": {
                    "code": failure.code,
                    "message": message,
                    "retryable": False,
                },
            }
            write_json(result_path, result)
            return result
        finally:
            scope.dispose()

        visible_metrics: dict[str, Any] = {}
        private_metrics: dict[str, Any] | None = None
        if mode == "train" and metrics:
            try:
                visible_metrics = beat_spec_public_metrics(metrics, visible=visible)
            except ValueError as error:
                raise VerifierFailure("invalid_evaluator_result", str(error)) from error
        elif mode == "eval" and "beats_reference" in metrics:
            private_metrics = _private_metrics(metrics)
        elif mode == "eval" and score == 0.0:
            private_metrics = {"beats_reference": 0}

        evidence = {
            "metrics.json": json.dumps(
                {
                    "mode": mode,
                    "raw_score": score,
                    "score_unbounded": unbounded,
                    "message": message,
                    "metrics": metrics,
                    "payload_sha256": sha256_file(payload),
                    "dataset_sha256": sha256_file(dataset)
                    if dataset.is_file()
                    else None,
                    "elapsed_seconds": round(time.time() - started, 3),
                },
                indent=2,
                sort_keys=True,
            ).encode("utf-8"),
        }
        write_evidence(evidence_path, evidence)
        result = {
            "status": "passed",
            "raw_score": score,
            "summary": message[:MAX_MESSAGE_CHARS],
            # Exact workload decisions stay in evidence, never in the result.
            "metrics": {"score_unbounded": unbounded, **visible_metrics},
        }
        if private_metrics is not None:
            result["private_metrics"] = private_metrics
        write_json(result_path, result)
        return result
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main(bundle: Path, entrypoint: str) -> int:
    result_path: Path | None = None
    try:
        result_path = _required_path("FRONTIER_RESULT_PATH")
        scrub_credentials()
        verify(
            bundle=bundle,
            entrypoint=entrypoint,
            payload=_required_path("FRONTIER_PAYLOAD_PATH"),
            dataset=_required_path("FRONTIER_DATASET_PATH"),
            mode=_mode(),
            result_path=result_path,
            evidence_path=_required_path("FRONTIER_EVIDENCE_PATH"),
        )
        return 0
    except VerifierFailure as failure:
        if result_path is not None:
            write_json(
                result_path,
                {
                    "status": "failed",
                    "summary": failure.message[:MAX_MESSAGE_CHARS],
                    "metrics": {},
                    "failure": {
                        "code": failure.code,
                        "message": failure.message[:MAX_MESSAGE_CHARS],
                        "retryable": False,
                    },
                },
            )
        print(f"{failure.code}: {failure.message}", file=sys.stderr)
        # Exit 0 marks a failed result as handled: a platform GPU failure, or one with evidence.
        return (
            0
            if failure.code == "verifier_gpu_error" or failure._failure_evidence_written
            else 1
        )
    except Exception as error:  # noqa: BLE001 - always write a result
        if result_path is not None:
            write_json(
                result_path,
                {
                    "status": "failed",
                    "summary": f"the verifier adapter raised {type(error).__name__}",
                    "metrics": {},
                    "failure": {
                        "code": "verifier_internal_error",
                        "message": f"{type(error).__name__}",
                        "retryable": False,
                    },
                },
            )
        traceback.print_exc()
        return 1
