import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
ORIGINAL = HERE.parents[1] / 'phasecoder-continuous-rotation'
sys.path.insert(0, str(BASE/'recipes'))
import phasecoder_1p5m_gates_20261202 as gate

R = gate.R
RECORD = json.loads((ORIGINAL/'result.json').read_text())
CHECKPOINT = ORIGINAL/'final-params.npz'
assert RECORD['complete'] and RECORD['step'] == 48000
assert R.tb.sha256(CHECKPOINT) == RECORD['checkpoint_sha256'] == 'c3baf150ceb4cd3b93777458dda2b210839684920cd42fd290259b9f8663ae78'


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()
