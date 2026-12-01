#!/usr/bin/env python3
"""Auditor's own test of the dITD near-tie explanation (SPATEX 2-8 matched, recovered-seed CUDA default-batch run).

Re-implements the official GCC-PHAT ITD (src/helpers/utils.py compute_itd_gccphat: FFT length next pow2 of n1+n2, PHAT
weighting with eps, irfft, lags -8..+8, argmax, tau = shift/8000 s) and the per-sample mean over valid-microphone pairs of
|ITD(pred) - ITD(target)| (network_TACDeFTAN2._spatial_metric_values). For every scene:
  - replicate our per-scene value from the stored output waveform and target WAV;
  - top-two margin per pair (pred and target).
For the scenes whose value differs from the authors' CSV: enumerate all flip combinations of near-tie pairs (threshold 1 % and
2 %) to the second-highest lag and report the reachable value set, whether the authors' value is in it, and a null: the
fraction of the scene's dITD grid values within the reachable range that are reachable.
Aligns ours and the authors' rows by sample_id.
"""
import csv
import io
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

torch.set_num_threads(1)
R = Path('/home/yereum/speech-official-XyMSS1/outputs/spatex-recovered-seed')
run = R / 'table-default-batch-cuda/3_var_match/500'
data = R / 'data/seg_2s/3_var_match'
FS, M = 8000, 8


def lags_and_margins(x):
    out = []
    for i, j in itertools.combinations(range(x.shape[0]), 2):
        s1, s2 = x[i:i + 1], x[j:j + 1]
        eps = torch.finfo(s1.dtype).eps
        n = s1.shape[-1] + s2.shape[-1]
        npad = 1 if n == 0 else 2 ** (n - 1).bit_length()
        r = torch.fft.fft(s1, n=npad, dim=-1) * torch.conj(torch.fft.fft(s2, n=npad, dim=-1))
        r = r / (torch.abs(r) + eps)
        cc = torch.fft.irfft(r, n=npad, dim=-1)
        cc = torch.cat((cc[:, -M:], cc[:, :M + 1]), dim=-1)[0]
        order = torch.argsort(cc, descending=True, stable=True)
        a = int(torch.argmax(cc))
        b = int(order[1]) if int(order[0]) == a else int(order[0])
        out.append((a - M, b - M, float((cc[a] - cc[b]) / cc[a].abs())))
    return out


def ditd(pl, tl):
    return float(np.mean([abs(p - t) * 1e6 / FS for p, t in zip(pl, tl)]))


author = {r['sample_id']: r for r in csv.DictReader(io.StringIO(subprocess.check_output(
    ['git', '-C', '/home/yereum/speech-official-XyMSS1/src/spatex', 'show', '9f9f2b5:results/per_scene/pact_full/3_var_match.csv'],
    text=True)))}
ours = {r['sample_id']: r for r in csv.DictReader((run / 'per_scene/seg_2s/3_var_match/spatex_variable/per_sample.csv').open())}
assert set(author) == set(ours)
rep_ok, rows, base = 0, [], {'agree': {'n': 0, 'pred_lt1': 0, 'pred_lt2': 0, 'any_lt2': 0},
                            'differ': {'n': 0, 'pred_lt1': 0, 'pred_lt2': 0, 'any_lt2': 0}}
for uid in sorted(author):
    n = int(json.loads((data / 'meta' / f'{uid}.json').read_text())['n_valid_mics'])
    assert n == int(author[uid]['n_valid_mics']) == int(float(ours[uid]['n_valid_mics']))
    out = torch.from_numpy(np.load(run / 'waveforms' / f'{uid}.npz')['output'].astype(np.float32))[:n]
    tgt = torch.from_numpy(sf.read(data / 'target' / f'{uid}.wav', dtype='float32')[0].T.copy())[:n]
    p, t = lags_and_margins(out), lags_and_margins(tgt)
    v = ditd([x[0] for x in p], [x[0] for x in t])
    mine, theirs = float(ours[uid]['delta_ITD_gccphat_mean']), float(author[uid]['delta_ITD_gccphat_mean'])
    rep_ok += abs(v - mine) < 1e-3
    key = 'differ' if abs(mine - theirs) >= 1e-3 else 'agree'
    b = base[key]
    b['n'] += 1
    b['pred_lt1'] += min(x[2] for x in p) < 0.01
    b['pred_lt2'] += min(x[2] for x in p) < 0.02
    b['any_lt2'] += min(min(x[2] for x in p), min(x[2] for x in t)) < 0.02
    if key == 'agree':
        continue
    entry = dict(scene=uid, mics=n, pairs=len(p), ours=mine, recomputed=v, authors=theirs)
    for thr in (0.01, 0.02):
        near = [('p', k) for k, x in enumerate(p) if x[2] < thr] + [('t', k) for k, x in enumerate(t) if x[2] < thr]
        reach = {}
        for size in range(0, len(near) + 1):
            for combo in itertools.combinations(near, size):
                pl, tl = [x[0] for x in p], [x[0] for x in t]
                for side, k in combo:
                    if side == 'p':
                        pl[k] = p[k][1]
                    else:
                        tl[k] = t[k][1]
                val = round(ditd(pl, tl), 6)
                reach.setdefault(val, size)
        step = 125.0 / len(p)
        lo, hi = min(reach), max(reach)
        grid = [round(lo + i * step, 6) for i in range(int(round((hi - lo) / step)) + 1)]
        hit = any(abs(val - theirs) < 1e-3 for val in reach)
        entry[f'thr{thr}'] = dict(near_pairs=len(near), combos=2 ** len(near), reachable_values=len(reach),
                                  grid_values_in_range=len(grid), authors_reachable=hit,
                                  min_flips_for_authors=min((s for val, s in reach.items() if abs(val - theirs) < 1e-3), default=None),
                                  null_fraction=len(reach) / max(1, len(grid)))
    rows.append(entry)
res = dict(replication_exact=rep_ok, base_rates=base, differing=rows)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1) + '\n')
print('replication', rep_ok, '/ 500'); print('base rates', json.dumps(base))
for e in rows:
    print(e['scene'], e['mics'], f"ours {e['ours']:.3f} authors {e['authors']:.3f}",
          ' | '.join(f"thr {k[3:]}: near {v['near_pairs']} reach {v['reachable_values']}/{v['grid_values_in_range']} hit {v['authors_reachable']} flips {v['min_flips_for_authors']}"
                     for k, v in e.items() if k.startswith('thr')))
