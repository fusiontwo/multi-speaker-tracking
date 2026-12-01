#!/usr/bin/env python3
"""Auditor check of the SPATEX demo 1-LSB claim, from the authors' per-microphone WAVs in the git repository (read via git show).

For fixed (4 mics) and matched (6 mics) demo scenes:
  1. authors' PCM = git show HEAD:docs/demo/audio/<scene>/<role>_mic<k>.wav (role: mixture, reference=target);
  2. compare with outputs/spatex-author-scenes/<scene>/published-<role>.wav (the file the repository's tool reads);
  3. compare our regenerated PCM (outputs/spatex-demo-rir-threads/<scene>/rir-threads-16.npz pcm_<role>) with the authors';
  4. distance of our float signal * 32767 (and * 32768) from the rounding boundary for differing and all samples,
     computed in float64 and in float32 arithmetic.
"""
import io
import json
import subprocess
import sys

import numpy as np
import soundfile as sf

SRC = '/home/yereum/speech-official-XyMSS1/src/spatex'
O = '/home/yereum/speech-official-XyMSS1/outputs'
res = {}
for scene, mics in (('fixed', 4), ('matched', 6)):
    z = np.load(f'{O}/spatex-demo-rir-threads/{scene}/rir-threads-16.npz')
    for role, gitrole in (('mixture', 'mixture'), ('target', 'reference')):
        chans = []
        for k in range(1, mics + 1):
            raw = subprocess.check_output(['git', '-C', SRC, 'show', f'HEAD:docs/demo/audio/{scene}/{gitrole}_mic{k}.wav'])
            x, sr = sf.read(io.BytesIO(raw), dtype='int16')
            assert sr == 8000 and x.ndim == 1
            chans.append(x)
        n = min(len(c) for c in chans)
        author = np.stack([c[:n] for c in chans], axis=1).astype(np.int64)
        pub, _ = sf.read(f'{O}/spatex-author-scenes/{scene}/published-{role}.wav', dtype='int16')
        pub = pub.astype(np.int64)
        same_as_published = pub.shape == author.shape and bool((pub == author).all())
        ours_pcm = z['pcm_' + role].astype(np.int64)
        ours_f = z[role].T.astype(np.float64)
        if ours_pcm.shape != author.shape:
            ours_pcm = ours_pcm.reshape(author.shape) if ours_pcm.size == author.size else ours_pcm
        m = min(len(ours_pcm), len(author))
        a, o, f = author[:m], ours_pcm[:m], ours_f[:m]
        diff = a != o
        entry = dict(author_shape=list(author.shape), ours_shape=list(ours_pcm.shape), git_equals_published_file=same_as_published,
                     samples=int(a.size), differing=int(diff.sum()), max_abs=int(np.abs(a - o).max()))
        for scale in (32767, 32768):
            for prec, arr in (('f64', f * scale), ('f32', (z[role].T.astype(np.float32)[:m] * np.float32(scale)).astype(np.float64))):
                frac = np.abs(arr - np.floor(arr) - 0.5)
                own_mismatch = int((np.clip(np.rint(arr), -32768, 32767).astype(np.int64) != o).sum())
                entry[f'scale{scale}_{prec}'] = dict(own_pcm_mismatches=own_mismatch,
                                                     differing_dist_max=float(frac[diff].max()) if diff.any() else None,
                                                     differing_dist_median=float(np.median(frac[diff])) if diff.any() else None,
                                                     all_dist_median=float(np.median(frac)),
                                                     n_all_within_differing_max=int((frac <= frac[diff].max()).sum()) if diff.any() else 0,
                                                     differing_where_rint_of_ours_equals_author=int((np.rint(arr)[diff] == a[diff]).sum()))
        res[f'{scene}-{role}'] = entry
        print(scene, role, json.dumps(entry))
json.dump(res, open(sys.argv[1], 'w'), indent=1)
