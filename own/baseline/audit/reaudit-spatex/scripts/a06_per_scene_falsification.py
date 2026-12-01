"""Re-audit step 6 (CPU): falsification diagnostic, SCORE-BASED (not identity evidence, post hoc by construction).
Per-scene reference SI-SNRi of our eval_doa_preservation offset-0 runs (CUDA, batch 2, fp32) against the authors' per-scene
CSV (src/spatex@9f9f2b5 results/per_scene/pact_full, their run_testsets detailed export). If the evaluated scenes were not the
authors' scenes, per-scene differences would be of the order of the between-scene spread (several dB); a shifted alignment
(index i vs i+1) is shown as that reference."""
import csv, io, json, subprocess, sys
from pathlib import Path
import numpy as np
TREE = '/home/yereum/speech-official-XyMSS1/src/spatex'
O = Path('/home/yereum/speech-official-XyMSS1/outputs/spatex-strict-20261201')
res = {}
for sub in ('1_4ch_fixed', '3_var_match'):
    blob = subprocess.check_output(['git', '-C', TREE, 'show', '9f9f2b5:results/per_scene/pact_full/%s.csv' % sub]).decode()
    au = {int(r['sample_id']): float(r['reference_scale_invariant_signal_noise_ratio_i']) for r in csv.DictReader(io.StringIO(blob))}
    ours = {}
    with open(O / 'eval-A' / ('doa-' + sub) / 'offset-+0/spatex_variable' / sub / 'per_sample.csv') as f:
        for r in csv.DictReader(f):
            ours[int(r['sample_id'])] = float(r['reference_scale_invariant_signal_noise_ratio_i'])
    a = np.array([au[i] for i in range(500)]); o = np.array([ours[i] for i in range(500)])
    d = o - a
    sh = np.roll(o, 1) - a
    res[sub] = dict(author_mean=float(a.mean()), ours_mean=float(o.mean()), mean_diff=float(d.mean()),
                    median_abs_diff=float(np.median(np.abs(d))), p95_abs_diff=float(np.percentile(np.abs(d), 95)),
                    max_abs_diff=float(np.abs(d).max()), argmax=int(np.abs(d).argmax()), n_over_0p1=int((np.abs(d) > 0.1).sum()),
                    n_over_1=int((np.abs(d) > 1).sum()), corr=float(np.corrcoef(a, o)[0, 1]),
                    shifted_by_one_median_abs_diff=float(np.median(np.abs(sh))), between_scene_sd=float(a.std()))
Path(sys.argv[1]).write_text(json.dumps(res, indent=1) + '\n'); print(json.dumps(res, indent=1))
