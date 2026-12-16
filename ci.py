#!/usr/bin/env python3
"""The checks every change must pass: `./ci.py`, from anywhere."""

import argparse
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


def python_files():
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py", ":!tasks", ":!.github"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    return [path for path in listed.decode().split("\0") if path]


def check_python():
    files = python_files()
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


def check_entries(entries, kind, args=()):
    # Checked together so that Pumpkin reports every problem in the batch.
    options = [f"--arg={arg}" for arg in args]
    details = ", " + " ".join(options) if options else ""
    print(f"==> pumpkin check, {len(entries)} {kind}{details}", flush=True)
    result = subprocess.run(
        [PUMPKIN, "check", *entries, *options], check=False, cwd=ROOT
    )
    if result.returncode != 0:
        scope = args[0] if args else kind
        raise Failure("pumpkin check found problems, as above, with " + scope)


def main():
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    try:
        run([PUMPKIN, "--version"])
        check_format()
        check_python()
        entries = tasks()
        check_entries(entries, "tasks", CODEX_ARGS)
        check_entries(entries, "tasks", ["agent=reference"])
    except Failure as failure:
        print(f"ci.py: {failure}", file=sys.stderr)
        return 1
    print("ci.py: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
