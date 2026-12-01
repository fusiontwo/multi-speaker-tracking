#!/usr/bin/env python3
"""Compare stored Nemotron prediction tensors between runs, recording by recording (CPU only, read-only).

Usage: ENV/bin/python -I nemo_pred_compare.py OUT.json RUN_A RUN_B [RUN_A RUN_B ...]
Per recording: identity of the ids, own length (from the manifest duration and the 10 ms output step), bitwise equality on
the own length, max |diff|, number of frame x speaker decisions (p > 0.5) that differ, and the max value in the padded tail.
"""
import json
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)
O = Path('/home/yereum/speech-official-XyMSS1/outputs')


def load(run):
    p = torch.load(O / run / 'predictions.pt', map_location='cpu', weights_only=True)
    meta, preds = p['metadata'], p['predictions']
    ids = meta['recording_ids']
    assert len(ids) == len(preds)
    rows = {Path(json.loads(l)['audio_filepath']).stem: json.loads(l) for l in (O / run / 'audio.jsonl').read_text().splitlines()}
    assert set(rows) == set(ids), (run, sorted(set(rows) ^ set(ids)))
    return meta, dict(zip(ids, preds)), rows


out = []
args = sys.argv[2:]
for a, b in zip(args[0::2], args[1::2]):
    ma, pa, ra = load(a)
    mb, pb, rb = load(b)
    common = sorted(set(pa) & set(pb))
    meta_diff = {k: (ma.get(k), mb.get(k)) for k in set(ma) | set(mb) if ma.get(k) != mb.get(k)}
    res = dict(a=a, b=b, n_a=len(pa), n_b=len(pb), common=len(common), meta_diff_keys=sorted(meta_diff), per={})
    allbit = True
    for uid in common:
        x, y = pa[uid][0], pb[uid][0]
        n_own = int(round(ra[uid]['duration'] * 100))  # 10 ms output frames
        n = min(n_own, x.shape[0], y.shape[0])
        xs, ys = x[:n].float(), y[:n].float()
        bit = torch.equal(x[:n], y[:n]) and x.dtype == y.dtype
        allbit &= bit
        res['per'][uid] = dict(shape_a=list(x.shape), shape_b=list(y.shape), dtype=(str(x.dtype), str(y.dtype)), own_frames=n_own,
                               compared=n, bitwise=bit, max_abs=float((xs - ys).abs().max()),
                               decisions_changed=int(((xs > 0.5) != (ys > 0.5)).sum()),
                               tail_max_a=float(x[n:].abs().max()) if x.shape[0] > n else 0.0,
                               tail_max_b=float(y[n:].abs().max()) if y.shape[0] > n else 0.0)
    res['all_bitwise'] = allbit and len(common) == len(pa) == len(pb)
    out.append(res)
    print(a, 'vs', b, 'common', len(common), 'all_bitwise', res['all_bitwise'], 'meta_diff', sorted(meta_diff))
    for uid, r in res['per'].items():
        print('   ', uid, r['shape_a'], r['shape_b'], 'n', r['compared'], 'bit', r['bitwise'], 'max', r['max_abs'], 'dec', r['decisions_changed'],
              'tail', r['tail_max_a'], r['tail_max_b'])
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
