#!/usr/bin/env python3
"""Re-derive each stored RTTM from the stored prediction tensor with the auditor's own binarizer (CPU, read-only).

Official path (read, not imported): bypass_postprocessing=True -> onset = offset = 0.5, no padding, no filtering
(vad_utils.predlist_to_timestamps / binarization_vectorized: p > 0.5 on, p < 0.5 off, p == 0.5 keeps the previous state,
start = first_on_frame * frame_len, end = first_off_frame * frame_len in float32, + offset, rounded to 2 decimals);
per speaker, intervals merged; label speaker_<k>; clipped at offset + duration; written as %.3f start and duration.
Usage: ENV/bin/python -I nemo_rttm_from_preds.py OUT.json RUN [RUN ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
O = Path('/home/yereum/speech-official-XyMSS1/outputs')


def segments(p, frame_len):
    on = p > 0.5
    off = p < 0.5
    state = np.zeros(len(p), dtype=bool)
    cur = False
    # vectorised hysteresis with onset == offset: equal-to-threshold frames keep the previous state
    ev = np.where(on | off)[0]
    if len(ev) == 0:
        return []
    last = np.maximum.accumulate(np.where(on | off, np.arange(len(p)), -1))
    state = np.where(last >= 0, on[np.maximum(last, 0)], False)
    padded = np.concatenate([[False], state, [False]]).astype(np.int8)
    d = np.diff(padded)
    starts = np.where(d > 0)[0]
    ends = np.where(d < 0)[0]
    fl = np.float32(frame_len)
    st = (starts.astype(np.float32) * fl).astype(np.float32)
    en = (ends.astype(np.float32) * fl).astype(np.float32)
    return [(round(float(a), 2), round(float(b), 2)) for a, b in zip(st, en) if b > a]


def merge(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


res = {}
for run in sys.argv[2:]:
    p = torch.load(O / run / 'predictions.pt', map_location='cpu', weights_only=True)
    ids, preds = p['metadata']['recording_ids'], p['predictions']
    sf = int(p['metadata']['output_subsampling_factor'])
    rows = {Path(json.loads(l)['audio_filepath']).stem: json.loads(l) for l in (O / run / 'audio.jsonl').read_text().splitlines()}
    n_ok = n_bad = 0
    bad = []
    for uid, t in zip(ids, preds):
        x = t[0].float().numpy()
        r = rows[uid]
        off, end = float(r['offset']), float(r['offset']) + float(r['duration'])
        lines = []
        for k in range(x.shape[1]):
            segs = merge([(s + off, e + off) for s, e in segments(x[:, k], 0.01 * sf)])
            for s, e in segs:
                e2 = min(e, end)
                if e2 <= s:
                    continue
                lines.append((float(f'{s:.3f}'), float(f'{e2 - s:.3f}'), f'speaker_{k}'))
        mine = sorted(lines)
        stored = sorted((float(l.split()[3]), float(l.split()[4]), l.split()[7]) for l in (O / run / 'rttm' / f'{uid}.rttm').read_text().splitlines() if l.strip())
        if mine == stored:
            n_ok += 1
        else:
            n_bad += 1
            a, b = set(mine), set(stored)
            bad.append(dict(uid=uid, only_mine=sorted(a - b)[:5], only_stored=sorted(b - a)[:5], n_mine=len(mine), n_stored=len(stored)))
    res[run] = dict(recordings=len(ids), identical=n_ok, differing=n_bad, examples=bad[:3], output_subsampling_factor=sf,
                    dtype=str(preds[0].dtype))
    print(run, 'recordings', len(ids), 'RTTM identical to own binarization', n_ok, 'differing', n_bad, bad[:1])
Path(sys.argv[1]).write_text(json.dumps(res, indent=1) + '\n')
