"""check_models.py ROOT: checks PaddleOCR's archives against ROOT/integrity-manifest.json and unpacks them."""

import hashlib
import json
import pathlib
import sys
import tarfile

root = pathlib.Path(sys.argv[1])
manifest = json.loads((root / "integrity-manifest.json").read_text())
assert manifest["complete"] and len(manifest["files"]) == 34
archives = [item for item in manifest["files"] if item["path"].startswith("ocr/")]
assert len(archives) == 3
for item in archives:
    path = root / item["path"]
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    assert path.stat().st_size == item["bytes"] and digest.hexdigest() == item["sha256"], item["path"]
for path in (root / "ocr").glob("*.tar"):
    with tarfile.open(path) as archive:
        archive.extractall(root / "ocr", filter="data")
