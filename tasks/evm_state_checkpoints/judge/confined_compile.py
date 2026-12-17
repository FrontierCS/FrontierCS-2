"""The compiler launcher of the judge's Spectrum builds (CMAKE_CXX_COMPILER_LAUNCHER).

CMake's compile rule runs `confined_compile.py SOURCE COMPILER ARGUMENTS...` in the build tree.
The compiler reads the header of the variant being built, a submitted one among them, so it runs
in a fresh instance of the shared isolate that reads only the Spectrum sources (SOURCE without
its build tree) and the include directories under the build tree, never the judge or another
variant's objects. The object and its dependency file come back to the paths the rule names.
"""
from __future__ import annotations

import sys
from pathlib import Path

import isolate  # the shared launcher; the judge puts its directory on PYTHONPATH

COMPILE_TIMEOUT_SECONDS = 600
OBJECT_BYTES = 256 << 20


def main(argv: list[str]) -> int:
    source, command = Path(argv[1]), list(argv[2:])
    build = source / "build"
    targets = {}
    for flag, name in (("-o", "object"), ("-MF", "depfile")):
        if command.count(flag) != 1:
            print(f"confined_compile.py: the compile rule has no single {flag}", file=sys.stderr)
            return 2
        at = command.index(flag) + 1
        targets[name] = Path(command[at])
        command[at] = "{out}/" + name
    included = {Path(arg[2:]) for arg in command if arg.startswith("-I") and len(arg) > 2}
    included |= {Path(command[i + 1]) for i, arg in enumerate(command[:-1]) if arg in ("-I", "-isystem")}
    read = sorted({path for path in source.iterdir() if path.name != "build"}
                  | {path for path in included if path.is_relative_to(build) and path.is_dir()})
    result = isolate.run(command, timeout_seconds=COMPILE_TIMEOUT_SECONDS,
                         read_paths=[str(path) for path in read], outputs=list(targets),
                         output_bytes=OBJECT_BYTES)
    sys.stdout.buffer.write(result.stdout)
    sys.stderr.buffer.write(result.stderr)
    if not result.ok or any(result.outputs.get(name) is None for name in targets):
        return result.returncode if result.returncode > 0 else 1
    for name, path in targets.items():
        path.write_bytes(result.outputs[name])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
