"""Shared paths and the frozen experiment design."""

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[2]
PREV = ROOT.parent / "active_discovery_sprint"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(PREV / "code"))
OUT = Path(os.environ.get("AUX_EXISTENCE_OUT", ROOT))
TMP = Path(os.environ.get("AUX_EXISTENCE_SCRATCH", "/dev/shm/aux-existence-3h"))
OLD_CACHE = Path(os.environ.get("DISCOVERY_SPRINT_CACHE", "/dev/shm/active-discovery-sprint"))
FS = 16000
SEED = 20261123
MANIFEST = BASE / "results/manifests_20261122/sessions.jsonl"
STEMS = BASE / "results/manifests/libricss_clean_references.jsonl"
SPATIAL = BASE / "results/metrics/spatialnet_full_source_recovery/epoch_001.pt"
MCA = BASE / "results/metrics/baseline_qualification/mca_spatial_repair/selected.pt"
MODES = ["No Verification", "Acoustic-only", "Spatial-only", "Acoustic + Spatial"]
CAP = 0.10


def read(p):
    return json.loads(Path(p).read_text())


def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stable(s):
    return hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()


def manifests():
    return {(v["dataset"], v["session"]): v for v in map(json.loads, MANIFEST.open())}


def cid(sid, b):
    return f"{sid}@{int(b):04d}"


def split_of(parent):
    return "train" if parent <= 3 else ("dev" if parent <= 5 else "test")
