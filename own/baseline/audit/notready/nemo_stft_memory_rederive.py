#!/usr/bin/env python3
"""Auditor re-derivation of evidence/inputs/nemotron-card-stft-memory.json (CPU only; writes only into this folder).

1. Analytic tensor sizes of one batched torch.stft (n_fft 512, hop 160, win 400, center, constant pad) for B x L float32:
   padded input B*(L+512)*4, windowed frames B*F*512*4, complex64 output B*257*F*8 with F = 1 + L // 160.
2. A small CPU measurement (2 x 6e6 samples, so well under the RAM limit) of the peak-RSS rise, to check the factor.
3. The card's sub-batches per channel from each scored run's manifest, following the official loop
   (sortformer_diar_models.oom_safe_feature_extraction) re-implemented here: presorted longest first, batches of batch_size,
   split when (count * max_length / 16000) > 36000.
"""
import json
import resource
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)
O = Path('/home/yereum/speech-official-XyMSS1/outputs')


def stft_bytes(B, L):
    F = 1 + L // 160
    return dict(padded_input=B * (L + 512) * 4, windowed_frames=B * F * 512 * 4, complex_output=B * 257 * F * 8,
                magnitude_pow2_extra=B * 257 * F * 8)


B, L = 2, 6_000_000
x = torch.randn(B, L)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
y = torch.stft(x, n_fft=512, hop_length=160, win_length=400, center=True, window=torch.hann_window(400, periodic=False),
               return_complex=True, pad_mode='constant')
rise = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 - before
parts = stft_bytes(B, L)
held = parts['padded_input'] + parts['windowed_frames'] + parts['complex_output']
measure = dict(input_bytes=B * L * 4, rise_bytes=rise, analytic_held_bytes=held, analytic_factor=held / (B * L * 4),
               measured_factor=rise / (B * L * 4), frames=int(y.shape[-1]), frames_formula=1 + L // 160)
del x, y


def partition(lengths, limit):
    if not (limit > 0 and limit < len(lengths) * max(lengths) / 16000):
        return [[0, len(lengths)]]
    out, start = [], 0
    while start < len(lengths):
        end, local = start + 1, lengths[start]
        while end < len(lengths):
            cand = max(local, lengths[end])
            if (end - start + 1) * cand / 16000 > limit:
                break
            local, end = cand, end + 1
        out.append([start, end])
        start = end
    return out


channels = {}
for ch in ('sdm', 'ihm', 'ali-far', 'ali-near', 'nsf-sc'):
    run = O / f'nemo-official-cu13-{ch}-30.4'
    cmd = json.loads((run / 'command.json').read_text())
    bs = int([a for a in cmd if a.startswith('batch_size=')][0].split('=')[1])
    lengths = sorted((round(json.loads(l)['duration'] * 16000) for l in (run / 'audio.jsonl').read_text().splitlines()), reverse=True)
    worst = None
    batches = []
    for i in range(0, len(lengths), bs):
        g = lengths[i:i + bs]
        cut = partition(g, 36000.0)
        ours = partition(g, 3000.0)
        batches.append(dict(n=len(g), longest_s=max(g) / 16000, card=cut, ours=ours))
        for s, e in cut:
            Lsub = max(g[s:e])
            b = stft_bytes(e - s, Lsub)
            tot = b['padded_input'] + b['windowed_frames'] + b['complex_output']
            if worst is None or tot > worst['stft_bytes']:
                worst = dict(sub_batch=[i + s, i + e], n=e - s, longest_samples=Lsub, input_gib=(e - s) * Lsub * 4 / 2**30,
                             stft_bytes=tot, stft_gib=tot / 2**30, complex_output_gib=b['complex_output'] / 2**30,
                             plus_pow2_gib=(tot + b['magnitude_pow2_extra']) / 2**30)
    channels[ch] = dict(recordings=len(lengths), batch_size=bs, batches=batches, worst_card_sub_batch=worst)
res = dict(measurement=measure, channels=channels)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps(measure))
for ch, v in channels.items():
    w = v['worst_card_sub_batch']
    print(ch, 'batches', [(b['n'], round(b['longest_s'], 1), b['card'], len(b['ours'])) for b in v['batches']],
          'worst card sub-batch input %.3f GiB -> STFT %.2f GiB (complex out %.2f GiB; + pow2 temp %.2f GiB)' % (
              w['input_gib'], w['stft_gib'], w['complex_output_gib'], w['plus_pow2_gib']))
