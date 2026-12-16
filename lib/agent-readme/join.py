"""Prints the agent's README: `python3 -I join.py <task> <platform> '<JSON metric pairs>'`.

In `<task>/README.md`, a line that is only `{metrics}` becomes the public metrics' bullets. A line
that is only `{<name>}` becomes `<task>/readme/<name>.md` if it exists, else
`<platform>/<name>.md`, joined the same way. A missing name or an unused task file fails, so a
misspelt name stops the build.
"""

import json
import re
import sys
from itertools import groupby
from pathlib import Path

SLOT = re.compile(r"\{([a-z]+)\}\n")


def lines(path):
    text = path.read_bytes().decode()
    if not text.endswith("\n"):
        sys.exit(f"join.py: {path} does not end with a newline: end its last line")
    return re.findall(r"[^\n]*\n", text)


def metric_bullets(metrics):
    if not metrics:
        return "- No task-specific metrics.\n"
    bullets = []
    for description, group in groupby(metrics, key=lambda pair: pair[1]):
        names = ", ".join(f"`{name}`" for name, _ in group)
        bullets.append(f"- {names}: {description}\n")
    return "".join(bullets)


def main(task, platform, metrics):
    own = task / "readme"
    used = set()

    def joined(path):
        out = []
        for line in lines(path):
            if line == "{metrics}\n":
                out.append(metric_bullets(metrics))
                continue
            slot = SLOT.fullmatch(line)
            if not slot:
                out.append(line)
                continue
            name = slot[1] + ".md"
            if (own / name).is_file():
                used.add(name)
                out.append(joined(own / name))
            elif (platform / name).is_file():
                out.append(joined(platform / name))
            else:
                sys.exit(
                    f"join.py: {path} names `{slot[1]}`, which neither {own} nor {platform} has: add {own / name}"
                )
        return "".join(out)

    readme = joined(task / "README.md")
    unused = sorted({p.name for p in own.glob("*")} - used) if own.is_dir() else []
    if unused:
        sys.exit(
            f"join.py: no line names {', '.join(unused)} of {own}: name each, or remove it"
        )
    sys.stdout.buffer.write(readme.encode())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]))
