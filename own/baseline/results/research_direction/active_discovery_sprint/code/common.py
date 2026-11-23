"""Shared I/O. The acoustic pipeline consumes the redacted cohort only."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BASE = HERE.parents[2]
sys.path.insert(0, str(BASE))
OUT = Path(os.environ.get('DISCOVERY_SPRINT_OUT', HERE))
SCRATCH = Path(os.environ.get('DISCOVERY_SPRINT_CACHE', '/dev/shm/active-discovery-sprint'))
MODEL = BASE/'checkpoints/espnet_libricss_xvector/0012_diarization_v1/exp/xvector_nnet_1a'
CONFIG = json.loads((HERE/'config.json').read_text())
MANIFEST = BASE/'results/manifests_20261122/sessions.jsonl'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False)+'\n')
    tmp.replace(path)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def cohort(stage=None):
    rows = read(OUT/'audio_cohort.json')
    return [r for r in rows if stage is None or r['split']==stage]


def unit(v):
    import numpy as np
    return v / max(float(np.linalg.norm(v)),1e-9)
