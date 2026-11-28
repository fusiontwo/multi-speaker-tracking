"""SPATEX: does a GCC-PHAT near-tie explain every scene whose dITD differs from the authors' first-release per-scene value?

    .artifacts/env/spatex-gpu/bin/python -I tools/spatex_ditd_flip_check.py SUBSET [RUN]      RUN defaults to table-default-batch-cuda

The official per-scene dITD (src/training/network_TACDeFTAN2.py, _spatial_metric_values; src/helpers/utils.py:443-478) is the mean
over all pairs of valid microphones of |ITD(output) - ITD(target)|. ITD is the argmax lag of the GCC-PHAT over +-8 lags at 8 kHz,
times 125 us. Steps:
1. Replication: recompute our dITD for every scene from the stored output waveforms and the target scenes, and count exact
   agreement with our own per-scene CSV. The rest is meaningful only if this agrees.
2. For each scene where our value differs from the authors' (results/per_scene/pact_full/<SUBSET>.csv at 9f9f2b5): list every
   pair whose top-two GCC-PHAT peaks lie within 1 % (output or target). Try every combination of moving such pairs to their
   second peak, and report the smallest set that reproduces the authors' value exactly (to 1e-3 us), with the margins involved.
A scene is explained if such a set exists; it is not, if no combination of near-tie flips gives the authors' value.
Writes evidence/inputs/spatex-ditd-flip-check-<SUBSET>.json.
"""
import csv
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
subset = sys.argv[1]
run = root/'outputs/spatex-recovered-seed'/(sys.argv[2] if len(sys.argv) > 2 else 'table-default-batch-cuda')/subset/'500'
data = root/'outputs/spatex-recovered-seed/data/seg_2s'/subset
FS, MAX_SHIFT, TIE = 8000, 8, 0.01  # the 1 % margin of the first near-tie analysis (spatex-ditd-near-tie-analysis.json), not raised


def gcc(sig1, sig2):  # official compute_itd_gccphat up to the argmax
    eps = torch.finfo(sig1.dtype).eps
    n = sig1.shape[-1] + sig2.shape[-1]
    n_padded = 1 if n == 0 else 2 ** (n - 1).bit_length()
    r = torch.fft.fft(sig1, n=n_padded, dim=-1) * torch.conj(torch.fft.fft(sig2, n=n_padded, dim=-1))
    r = r / (torch.abs(r) + eps)
    cc = torch.fft.irfft(r, n=n_padded, dim=-1)
    return torch.cat((cc[..., -MAX_SHIFT:], cc[..., :MAX_SHIFT + 1]), dim=-1)


def pairs(x):
    out = []
    for i, j in itertools.combinations(range(x.shape[0]), 2):
        v = gcc(x[i:i + 1], x[j:j + 1])[0]
        top = torch.topk(v, 2)
        out.append(dict(pair=[i, j], lag=int(torch.argmax(v)) - MAX_SHIFT, second=int(top.indices[1]) - MAX_SHIFT,
                        margin=float((top.values[0] - top.values[1]) / top.values[0].abs())))
    return out


def ditd(pred_lags, tgt_lags):
    return float(np.mean([abs(p - t) * 1e6 / FS for p, t in zip(pred_lags, tgt_lags)]))


author = {r['sample_id']: r for r in csv.DictReader(io.StringIO(subprocess.check_output(
    ['git', '-C', str(root/'src/spatex'), 'show', f'9f9f2b5:results/per_scene/pact_full/{subset}.csv'], text=True)))}
ours = list(csv.DictReader((run/'per_scene/seg_2s'/subset/'spatex_variable/per_sample.csv').open()))
ids = sorted(author)
assert len(ours) == len(ids) == 500
replicated, rows = 0, []
assert [str(r['sample_id']).zfill(6) for r in ours] == ids, 'scenes are compared by ID: our CSV must list the authors\' IDs in order'
for uid, mine in zip(ids, ours):
    assert int(mine['n_valid_mics']) == int(author[uid]['n_valid_mics']), uid
    n = int(json.loads((data/'meta'/f'{uid}.json').read_text())['n_valid_mics'])
    out = torch.from_numpy(np.load(run/'waveforms'/f'{uid}.npz')['output'].astype(np.float32))[:n]
    tgt = torch.from_numpy(sf.read(data/'target'/f'{uid}.wav', dtype='float32')[0].T.copy())[:n]
    p, t = pairs(out), pairs(tgt)
    value = ditd([x['lag'] for x in p], [x['lag'] for x in t])
    replicated += abs(value - float(mine['delta_ITD_gccphat_mean'])) < 1e-3
    target_value = float(author[uid]['delta_ITD_gccphat_mean'])
    if abs(float(mine['delta_ITD_gccphat_mean']) - target_value) < 1e-3:
        continue
    near = [('pred', k) for k, x in enumerate(p) if x['margin'] < TIE] + [('target', k) for k, x in enumerate(t) if x['margin'] < TIE]
    found = None
    for size in range(1, len(near) + 1):
        for combo in itertools.combinations(near, size):
            pl, tl = [x['lag'] for x in p], [x['lag'] for x in t]
            for side, k in combo:
                (pl if side == 'pred' else tl)[k] = (p if side == 'pred' else t)[k]['second']
            if abs(ditd(pl, tl) - target_value) < 1e-3:
                found = [dict(side=side, pair=(p if side == 'pred' else t)[k]['pair'], margin=round((p if side == 'pred' else t)[k]['margin'], 5))
                         for side, k in combo]
                break
        if found:
            break
    rows.append(dict(scene=uid, mics=n, ours=float(mine['delta_ITD_gccphat_mean']), recomputed=value, authors=target_value,
                     near_tie_pairs=len(near), explained=found is not None, flips=found))
result = dict(subset=subset, run=str(run.relative_to(root/'outputs')), tie_threshold=TIE, scenes=500,
              replication_exact=replicated, differing=len(rows), explained=sum(r['explained'] for r in rows), rows=rows,
              tool_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
(base/'evidence/inputs'/f'spatex-ditd-flip-check-{subset}.json').write_text(json.dumps(result, indent=1)+'\n')
print(subset, 'replication', replicated, '/ 500; differing', len(rows), '; explained by near-tie flips', result['explained'],
      [(r['scene'], len(r['flips'] or []), [f['margin'] for f in r['flips'] or []]) for r in rows])
