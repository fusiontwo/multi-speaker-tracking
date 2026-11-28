"""SPATEX demo scenes: are the 1-LSB differences to the authors published PCM16 pure rounding? For every differing sample, the
distance of our float32 signal (scaled by the writer scale) from the rounding boundary k + 0.5 is measured.

    env/spatex/bin/python -I tools/spatex_lsb_rounding.py
"""
import json, sys
import numpy as np, soundfile as sf
R = '/home/yereum/speech-official-XyMSS1/outputs'
out = {}
for scene in ('fixed', 'matched'):
    z = np.load(f'{R}/spatex-demo-rir-threads/{scene}/rir-threads-16.npz')
    for role in ('mixture', 'target'):
        ours_float = z[role].T.astype(np.float64)          # (samples, mics), our float32 signal before PCM16
        ours_pcm = z['pcm_'+role].astype(np.int64)
        author, _ = sf.read(f'{R}/spatex-author-scenes/{scene}/published-{role}.wav', dtype='int16')
        author = author.astype(np.int64)
        n = min(len(author), len(ours_pcm)); ours_float, ours_pcm, author = ours_float[:n], ours_pcm[:n], author[:n, :ours_pcm.shape[1]]
        # which scale reproduces our own PCM from our float signal
        scales = {s: int((np.clip(np.rint(ours_float * s), -32768, 32767).astype(np.int64) != ours_pcm).sum()) for s in (32767, 32768)}
        scale = min(scales, key=scales.get)
        scaled = ours_float * scale
        frac = np.abs(scaled - np.floor(scaled) - 0.5)          # distance of the scaled value from the rounding boundary k + 0.5
        diff = ours_pcm != author
        out[f'{scene}-{role}'] = dict(samples=int(diff.size), differing=int(diff.sum()), max_abs_lsb=int(np.abs(ours_pcm - author).max()),
                                      writer_scale=scale, own_pcm_mismatches_at_scale=scales,
                                      differing_distance_to_boundary_max=float(frac[diff].max()) if diff.any() else None,
                                      differing_distance_to_boundary_median=float(np.median(frac[diff])) if diff.any() else None,
                                      all_samples_distance_median=float(np.median(frac)),
                                      all_samples_within_differing_max=int((frac <= (frac[diff].max() if diff.any() else 0)).sum()))
print(json.dumps(out, indent=1))
