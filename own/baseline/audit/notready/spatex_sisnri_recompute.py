"""Recompute the official reference-channel SI-SNRi and SNRi from the stored output waveforms and scene WAVs (CPU, read-only),
and compare with the run's own per_sample.csv, by sample_id."""
import csv, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
torch.set_num_threads(1)
R = Path('/home/yereum/speech-official-XyMSS1/outputs/spatex-recovered-seed')
table, subset = sys.argv[1], sys.argv[2]
run = R/table/subset/'500'; data = R/'data/seg_2s'/subset
rows = {r['sample_id']: r for r in csv.DictReader((run/'per_scene/seg_2s'/subset/'spatex_variable/per_sample.csv').open())}
eps = torch.finfo(torch.float32).eps
def si_snr(p, t):
    a = ((p*t).sum() + eps) / ((t**2).sum() + eps); ts = a*t; n = ts - p
    return 10*torch.log10(((ts**2).sum() + eps) / ((n**2).sum() + eps))
def snr(p, t):
    return 10*torch.log10(((t**2).sum() + eps) / (((t-p)**2).sum() + eps))
d1, d2 = [], []
for uid, r in sorted(rows.items()):
    out = torch.from_numpy(np.load(run/'waveforms'/f'{uid}.npz')['output'].astype(np.float32))[0]
    tgt = torch.from_numpy(sf.read(data/'target'/f'{uid}.wav', dtype='float32')[0][:, 0].copy())
    mix = torch.from_numpy(sf.read(data/'mixture'/f'{uid}.wav', dtype='float32')[0][:, 0].copy())
    v1 = float(si_snr(out, tgt) - si_snr(mix, tgt)); v2 = float(snr(out, tgt) - snr(mix, tgt))
    d1.append(abs(v1 - float(r['reference_scale_invariant_signal_noise_ratio_i']))); d2.append(abs(v2 - float(r['reference_signal_noise_ratio_i'])))
res = dict(table=table, subset=subset, scenes=len(d1), sisnri_max_abs_diff=max(d1), sisnri_median=float(np.median(d1)), snri_max_abs_diff=max(d2),
           n_sisnri_over_1e3=int(sum(x > 1e-3 for x in d1)))
print(json.dumps(res)); json.dump(res, open(f'spatex_sisnri_recompute_{table}_{subset}.json', 'w'), indent=1)
