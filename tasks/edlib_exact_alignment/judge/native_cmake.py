"""Canonical CMake build/execute contract.

Builds run serially on one pinned CPU with bounded wall time and output, each in a fresh
instance of the shared isolate launcher (tasks/shared/lib/isolate.py) working on a copy of its
tree, so the compiler reads nothing of the judge. A native handle is resolved again immediately
before execution. No target-name or source-filename-only fallback is permitted. Every
candidate/reference executable runs in a fresh isolate instance too (run_native).
"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import io
import os
import shlex
import tarfile
import time
import isolate  # the shared launcher, beside edit_scope in the Verifier base
from cmake_entrypoint import request_codemodel, resolve_cmake_entrypoint


class NativeError(RuntimeError):
    pass


@dataclass(frozen=True)
class NativeExecutable:
    source: Path
    build: Path
    entrypoint: str
    target: str
    artifact: Path

    @property
    def parent(self):
        return self.artifact.parent

    def resolve_for_execution(self):
        actual = resolve_cmake_entrypoint(self.source, self.build,
                                         self.entrypoint, self.target)
        if actual != self.artifact:
            raise NativeError('CMake artifact changed since build')
        return actual

    def __str__(self):
        return str(self.artifact)


# Fixed, judge-owned environment for every native run (the launcher adds PATH, HOME, TMPDIR
# and LANG of the instance). Nothing from the verifier's own environment reaches the process.
NATIVE_ENV = {'LC_ALL': 'C', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
              'MKL_NUM_THREADS': '1'}
NATIVE_OUTPUT_LIMIT = 32 * 1024**2
NATIVE_MEMORY_BYTES = 4 * 1024**3
NATIVE_CPU_SECONDS = 900
BUILD_OUTPUT_LIMIT = 1024**3


@contextmanager
def _one_cpu():
    """Pins the judge, and so an instance it launches, to its first CPU for the block."""
    previous = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(previous)})
    try:
        yield
    finally:
        os.sched_setaffinity(0, previous)


def run_native(executable, args, stage, deadline):
    """One candidate/reference executable run in a fresh shared isolate instance.

    `stage` is a directory holding the executable and its inputs; the instance gets a private
    writable copy of it as its working directory ({work}). `executable` and `args` name files
    relative to it. The instance cannot read the judge, write anything that outlives the run,
    use the network, signal, create threads or processes (syscalls="strict"), and is pinned to
    one CPU (the judge pins itself around the call; the launcher and the command inherit it).
    Returns (stderr followed by stdout, elapsed seconds): the elapsed time is the launcher's
    fork-to-exit stamp of the command alone (Result.command_seconds).
    """
    remaining = min(900, deadline - time.monotonic())
    if remaining <= 0:
        raise NativeError('verification timeout')
    with _one_cpu():
        result = isolate.run(
            ['{work}/' + str(executable), *[str(a) for a in args]], tree=stage,
            timeout_seconds=remaining, env=NATIVE_ENV, syscalls='strict',
            memory_bytes=NATIVE_MEMORY_BYTES, cpu_seconds=NATIVE_CPU_SECONDS,
            output_bytes=NATIVE_OUTPUT_LIMIT)
    if result.timed_out:
        raise NativeError('process timeout')
    if result.limit:
        raise NativeError(result.limit + ' limit')
    if result.returncode:
        raise NativeError('build or executable failed')
    # stderr first: the only valid stderr is the instrumented build's collector line, written
    # unbuffered while the program's stdout is still in its stdio buffer (the order the former
    # single pipe gave). Any other byte on stderr makes the output invalid either way.
    output = result.stderr + result.stdout
    if len(output) > NATIVE_OUTPUT_LIMIT:
        raise NativeError('output limit')
    if not result.command_seconds > 0:
        raise NativeError('invalid elapsed time')
    return output.decode('utf8', errors='replace'), result.command_seconds


def _build(script, output, deadline, *, tree=None, inputs=None, before_process=None,
           receipts=None):
    """`script` (sh, with the instance's out/ as $1) in a fresh isolate instance on one pinned
    CPU, bounded in time and output; returns the file it leaves in $1 as `output`.

    The instance works on a copy of `tree` and reads `inputs` read-only, and otherwise only the
    system directories: an #include or .incbin of a judge file fails the build.
    """
    if before_process is not None:
        before_process()
    started = time.monotonic()
    remaining = min(1800, deadline - time.monotonic())
    if remaining <= 0:
        raise NativeError('verification timeout')
    argv = ['sh', '-c', script, 'build', '{out}']
    with _one_cpu():
        result = isolate.run(argv, tree=None if tree is None else str(tree), inputs=inputs,
                             outputs=[output], timeout_seconds=remaining, env=NATIVE_ENV,
                             output_bytes=BUILD_OUTPUT_LIMIT)
    if receipts is not None:
        receipts.append({'argv': argv, 'exit_code': result.returncode,
                         'wall_seconds': time.monotonic()-started,
                         'output_bytes': len(result.stdout) + len(result.stderr)})
    if result.timed_out:
        raise NativeError('process timeout')
    if result.limit:
        raise NativeError(result.limit + ' limit')
    if result.returncode or result.outputs.get(output) is None:
        raise NativeError('build or executable failed')
    return result.outputs[output]


def build_program(argv, inputs, target, deadline, *, before_process=None, receipts=None):
    """One compiler command over `inputs` ({name: path}, named as {in}/name in `argv`) that
    writes {out}/program, in a fresh instance (_build); the program is written to `target`."""
    script = shlex.join(argv) + ' >/dev/null 2>&1\n'
    program = _build(script, 'program', deadline, inputs=inputs,
                     before_process=before_process, receipts=receipts)
    Path(target).write_bytes(program)
    Path(target).chmod(0o755)
    return Path(target)


def build_cmake_entrypoint(source, build, entrypoint, target, deadline, *,
                           sanitize=False, before_process=None, receipts=None):
    """Configure and build serially in a fresh instance (_build) working on a copy of `source`,
    unpack its build tree at `build`, then bind the original compiled source to its artifact."""
    source, build = Path(source).resolve(), Path(build).resolve()
    relative = build.relative_to(source).as_posix()
    request_codemodel(build)
    command = ['cmake', '-S', '.', '-B', relative, '-DCMAKE_BUILD_TYPE=Release']
    if sanitize:
        command += ['-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer',
                    '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined']
    script = ('set -e\n'
              + shlex.join(command) + ' >/dev/null 2>&1\n'
              + shlex.join(['cmake', '--build', relative, '-j1']) + ' >/dev/null 2>&1\n'
              + 'tar -cf "$1/build.tar" -C ' + shlex.quote(relative) + ' .\n')
    archive_bytes = _build(script, 'build.tar', deadline, tree=source,
                  before_process=before_process, receipts=receipts)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as archive:
        archive.extractall(build, filter='data')
    artifact = resolve_cmake_entrypoint(source, build, entrypoint, target)
    return NativeExecutable(source, build, entrypoint, target, artifact)
