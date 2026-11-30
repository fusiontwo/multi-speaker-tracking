"""Check 4: the runner's causal_gain_db (frozen runner 4b413cf0, imported read-only) uses only past frames and one scalar
per frame: perturb frames >= k and verify g[0..k] unchanged; perturb frame k-1 and verify g[k] can change.
Also: the gain is applied identically to all microphones (from the stored arrays: out level - in level == gain).
Writes out/c4_causality.json."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path('/home/yereum/proj/multi-speaker/own/baseline')
RUNNER = PKG / 'recipes/phasecoder_research_20261130.py'
assert hashlib.sha256(RUNNER.read_bytes()).hexdigest().startswith('4b413cf0')
sys.path.insert(0, str(PKG / 'recipes'))
import phasecoder_research_20261130 as r  # noqa: E402

frozen = json.loads((r.OUT / 'frozen-design.json').read_text())['design']
d = dict(r.DESIGN)
assert all(d[k] == frozen[k] for k in ('T_dbfs', 'N_frames', 'M_frames', 'D_db', 'G_min_db', 'G0_db'))
cap = frozen['G_max_db']
rng = np.random.default_rng(1)
viol, sens = 0, 0
for trial in range(300):
    n = int(rng.integers(5, 120))
    P = 10 ** (rng.uniform(-9, -2, n))
    g = r.causal_gain_db(P, cap)
    k = int(rng.integers(1, n))
    P2 = P.copy()
    P2[k:] = 10 ** (rng.uniform(-9, -1, n - k))
    g2 = r.causal_gain_db(P2, cap)
    viol += int(not np.array_equal(g[:k + 1], g2[:k + 1]))
    P3 = P.copy()
    P3[k - 1] *= 1000.0
    sens += int(r.causal_gain_db(P3, cap)[k] != g[k])
# per-microphone: the stored npz holds one gain per frame; check that out-level - in-level == gain (common scalar)
z = np.load(r.OUT / 'holdout-locata' / 'eval-task5-recording2.npz')
diff = (z['outlv__agc_off+0'] - z['inlv__agc_off+0']) - z['gain__agc_off+0']
res = dict(trials=300, future_perturbation_changed_past_or_current_gain=viol,
           past_perturbation_changed_gain_trials=sens, cap_db=cap,
           out_minus_in_level_minus_gain_max_abs_db=float(np.max(np.abs(diff))),
           code_note='run_variants: frames = x.reshape(n, 4000, M) * 10**(g/20)[:, None, None] -> one scalar per frame broadcast '
                     'over all samples and microphones; clipped = sum(|frames| >= 1) on exactly the frames fed to the model')
out = PKG / 'audit/phasecoder-research-review-20261130/out/c4_causality.json'
out.write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps(res, indent=1))
