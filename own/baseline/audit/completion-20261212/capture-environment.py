"""Capture effective package versions, including packages shadowed by a pinned source overlay."""
import importlib.metadata as im
import json
import platform
import sys
from pathlib import Path

packages = {}
for d in im.distributions():
    packages.setdefault(d.metadata['Name'].lower().replace('_','-'),d.version)
Path(sys.argv[1]).write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),effective_versions=packages),sort_keys=True,indent=2)+"\n")
