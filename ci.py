#!/usr/bin/env python3
"""The checks every change must pass: `./ci.py`, from anywhere."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUMPKIN = ROOT / "pumpkin"

# Codex's default tool mode needs a model whose entry `lib/codex-catalog` carries.
CODEX_ARGS = ["agent=codex", "model=gpt-6.1-terra"]

RUFF = "ruff==0.17.7"
TY = "ty==1.4.0"
# ty resolves the shared verifier's imports against the verifier base's Python and wheels.
VERIFIER_PYTHON = "3.12"
VERIFIER_REQUIREMENTS = ROOT / "lib/verifier-base/requirements.txt"
TASK_PYTHON_RULES = "F401,F811,F841,F821,ERA001"
# Upstream copies stay as upstream wrote them; what the agent sees is part of the task; and a
# verifier recipe pins the SHA-256 of the evaluators under eval/ and train/ and of those named.
TASK_PYTHON_EXCLUDED = [
    "**/*vendor*/**",
    "**/upstream*/**",
    "**/reference_tree/**",
    "tasks/lrr/judge/judge_assets/**",
    "tasks/representation_frechet_loss/judge/judge_deps/eval_all_fds.py",
    "tasks/progent_privilege_control/judge/trusted/**",
    "tasks/*/agent-base/**",
    "tasks/*/harness/**",
    "tasks/*/eval/**",
    "tasks/*/train/**",
    "tasks/*/verifier/train/**",
    "tasks/fast_kv_compaction/judge/evaluator.py",
    "tasks/sparse_video_attention_policy/judge/evaluator.py",
]


class Failure(Exception):
    """A failed check, with what to tell the person running it."""


def run(command, **options):
    result = subprocess.run(command, check=False, **options)
    if result.returncode != 0:
        raise Failure(
            f"`{' '.join(map(str, command))}` exited with {result.returncode}"
        )


def tasks():
    directories = sorted(path for path in (ROOT / "tasks").iterdir() if path.is_dir())
    missing = [path.name for path in directories if not (path / "task.star").is_file()]
    if missing or not directories:
        raise Failure(
            f"tasks/ has no task.star in {missing or 'any directory'}: give each task one"
        )
    return [f"tasks/{path.name}/task.star" for path in directories]


def check_format():
    print("==> pumpkin fmt --check", flush=True)
    run([PUMPKIN, "fmt", "--check"], cwd=ROOT)


def tracked_files(*pathspecs):
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", *pathspecs],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    return [path for path in listed.decode().split("\0") if path]


def check_python():
    files = tracked_files("*.py", ":!tasks", ":!.github")
    print(
        f"==> ruff format --check, ruff check, ty check: {len(files)} files", flush=True
    )
    run(["uvx", RUFF, "format", "--check", *files], cwd=ROOT)
    run(["uvx", RUFF, "check", *files], cwd=ROOT)
    with tempfile.TemporaryDirectory() as environment:
        run(["uv", "venv", "--quiet", "--python", VERIFIER_PYTHON, environment])
        run(
            [
                "uv",
                "pip",
                "install",
                "--quiet",
                "--python",
                environment,
                "--require-hashes",
                "--requirement",
                VERIFIER_REQUIREMENTS,
            ]
        )
        # The image puts `shared/lib`'s modules beside the verifier.
        run(
            [
                "uvx",
                TY,
                "check",
                "--python",
                environment,
                "--extra-search-path",
                "shared/lib",
                *files,
            ],
            cwd=ROOT,
        )


def check_task_python():
    files = tracked_files("tasks/*.py", ":!tasks/*/repo/**")
    print(f"==> ruff check {TASK_PYTHON_RULES}: {len(files)} task files", flush=True)
    run(
        [
            "uvx",
            RUFF,
            "check",
            "--no-cache",
            "--isolated",
            "--force-exclude",
            "--extend-exclude",
            ",".join(TASK_PYTHON_EXCLUDED),
            "--select",
            TASK_PYTHON_RULES,
            *files,
        ],
        cwd=ROOT,
    )


def check_recipes():
    files = tracked_files("*Dockerfile", "*.Dockerfile")
    print(
        f"==> starter modes set in a stage of their own: {len(files)} recipes",
        flush=True,
    )
    late = []
    for path in files:
        lines = (ROOT / path).read_text().replace("\\\n", " ").splitlines()
        starts = [
            i
            for i, line in enumerate(lines)
            if line.lstrip().upper().startswith("FROM ")
        ]
        last_stage = lines[starts[-1] if starts else 0 :]
        if any(
            line.lstrip().upper().startswith("RUN ") and "agent-permissions.sh" in line
            for line in last_stage
        ):
            late.append(path)
    if late:
        raise Failure(
            f"{', '.join(late)} run agent-permissions.sh in the image's last stage: a layer "
            "that changes the modes of an earlier layer's files stores each file again. "
            "Copy the starter and run the script in a stage of its own, then "
            "`COPY --from=<that stage> /frontier /frontier`"
        )


def check_entries(entries, args):
    # Check the workflows independently of the developer's providers and model keys.
    env = os.environ.copy()
    if not os.path.isabs(env.get("XDG_CACHE_HOME", "")):
        env["XDG_CACHE_HOME"] = str(Path.home() / ".cache")
    env.pop("HOME", None)

    options = [word for arg in args for word in ("--arg", arg)]
    print(f"==> pumpkin check, {len(entries)} tasks, {' '.join(options)}", flush=True)
    result = subprocess.run(
        [PUMPKIN, "check", *entries, *options], check=False, cwd=ROOT, env=env
    )
    if result.returncode != 0:
        raise Failure(f"pumpkin check failed for {args[0]}")


def main():
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    try:
        run([PUMPKIN, "--version"])
        check_format()
        check_recipes()
        check_python()
        check_task_python()
        entries = tasks()
        check_entries(entries, CODEX_ARGS)
        check_entries(entries, ["agent=reference"])
    except Failure as failure:
        print(f"ci.py: {failure}", file=sys.stderr)
        return 1
    print("ci.py: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
