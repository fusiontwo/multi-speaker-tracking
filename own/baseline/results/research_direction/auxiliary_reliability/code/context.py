"""Paths for the follow-up; frozen sprint files are read-only inputs."""

import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
PRE = HERE.parent / "auxiliary_existence_3h"
SPRINT = HERE.parent / "active_discovery_sprint"
BASE = HERE.parents[2]
OUT = Path(os.environ.get("RELIABILITY_OUT", HERE))
OUT.mkdir(exist_ok=True, parents=True)
Path(os.environ.setdefault("AUX_EXISTENCE_SCRATCH", "/dev/shm/aux-verification-reliability")).mkdir(
    parents=True, exist_ok=True
)
sys.path.insert(0, str(PRE / "code"))
SEED = 20261124
FS = 16000
POLICIES = ["Acoustic-only", "Spatial-only", "Acoustic + Spatial"]
UNKNOWN = "UNVERIFIABLE"


def load(path):
    return json.loads(Path(path).read_text())


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def stable(text):
    return hashlib.sha256(f"{SEED}/{text}".encode()).hexdigest()
