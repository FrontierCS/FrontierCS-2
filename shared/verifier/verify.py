"""Verifier entrypoint of every task built on frontier-verifier-base."""

import json
from pathlib import Path

from fcs2_verifier import main

if __name__ == "__main__":
    parameters = json.loads(
        Path("/opt/frontier/verifier.json").read_text(encoding="utf-8")
    )
    raise SystemExit(main(Path("/opt/frontier/task"), parameters["entrypoint"]))
