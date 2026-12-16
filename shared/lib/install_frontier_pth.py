"""Put a directory on the running interpreter's default import path.

    <python> install_frontier_pth.py /opt/frontier

Run it at image build time with each interpreter that runs judge code.
"""

import sys
import sysconfig
from pathlib import Path

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_absolute():
    raise SystemExit("usage: install_frontier_pth.py <absolute directory>")
site_packages = Path(sysconfig.get_paths()["purelib"])
site_packages.mkdir(parents=True, exist_ok=True)
with (site_packages / "frontier.pth").open("x", encoding="utf-8") as pth:
    pth.write(sys.argv[1] + "\n")
