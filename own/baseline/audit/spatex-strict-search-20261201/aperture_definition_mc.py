"""Which aperture definition is the published unmatched demo geometry consistent with?
Paper (main.tex:376-381): random arrays 'with apertures of 5-25 cm. Aperture denotes the maximum
distance between any microphone pair', then 1-cm position perturbations.
Code (dataset.py:380-392): xyz = (U[0,1)^3 - 0.5) * aperture, z *= 0.2, centred, + N(0, 0.01^2).
Aperture value fixed by the Python stream (recovered rule, seg_6s 4_var_unmatch index 2; the
same value under both definitions). Statistic: max pairwise distance of the 8 published
coordinates (0.2237 m). Monte Carlo of that statistic under both definitions; numpy only.
Usage: aperture_definition_mc.py APERTURE OBSERVED_MAXDIST N_MICS OUT_JSON
"""
import json
import sys

import numpy as np

a, observed, n, out = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rs = np.random.RandomState(20261201)
trials = 200000


def maxdist(x):
    d = x[:, :, None, :] - x[:, None, :, :]
    return np.sqrt((d ** 2).sum(-1)).reshape(len(x), -1).max(1)


u = rs.rand(trials, n, 3) - 0.5
u[:, :, 2] *= 0.2
u -= u.mean(1, keepdims=True)
jitter = rs.randn(trials, n, 3) * 0.01
code = maxdist(u * a + jitter)
paper_unit = u / maxdist(u)[:, None, None]
paper = maxdist(paper_unit * a + jitter)
res = dict(aperture_m=a, observed_max_pair_distance_m=observed, n_mics=n, trials=trials,
           seed=20261201,
           code_definition=dict(p_ge_observed=float((code >= observed).mean()),
                                q05=float(np.quantile(code, 0.05)), q50=float(np.median(code)),
                                q95=float(np.quantile(code, 0.95))),
           paper_definition=dict(p_ge_observed=float((paper >= observed).mean()),
                                 q05=float(np.quantile(paper, 0.05)), q50=float(np.median(paper)),
                                 q95=float(np.quantile(paper, 0.95)), max=float(paper.max())))
open(out, 'w').write(json.dumps(res, indent=1) + '\n')
print(json.dumps(res))
