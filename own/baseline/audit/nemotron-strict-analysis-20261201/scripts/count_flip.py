"""Which recording flips the AliMeeting Test Far 0.64 s speaker count between the two official stacks, and why (CPU, read-only).

For every Track B / diagnostic run of ali-far (all latencies) and the stored predictions.pt (A = cu13, B = cu12, T28 = torch 2.8.0
diagnostic, zstd-compressed tensors), per recording and per output channel (8 streams, 10 ms frames, post-processing bypassed:
onset = offset = 0.5, so a channel counts as a speaker iff at least one frame exceeds 0.5):
  max posterior, number of frames > 0.5, seconds > 0.5, first frame > 0.5 (s), and the RTTM label totals.
Reported in full for the recordings whose hypothesis count differs across stacks, and the margin (max posterior of the weakest
counted stream and of the strongest uncounted stream) for every recording.
Usage: CUDA_VISIBLE_DEVICES= <nemotron-official-cu13 python> -I count_flip.py OUT.json
"""
import io
import json
import subprocess
import sys
from pathlib import Path

import torch

OUT = Path('/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs')


def load_preds(folder):
    p = folder / 'predictions.pt'
    if p.is_file():
        d = torch.load(p, map_location='cpu', weights_only=False)
    else:
        raw = subprocess.run(['zstd', '-dc', str(folder / 'predictions.pt.zst')], check=True, capture_output=True).stdout
        d = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
    if isinstance(d, dict) and 'predictions' in d:
        ids = d['metadata']['recording_ids']
        preds = d['predictions']
    else:
        raise SystemExit(f'unknown prediction format in {folder}')
    return {u: t.squeeze(0).float() for u, t in zip(ids, preds)}


def rttm_labels(path):
    tot = {}
    for line in path.read_text().splitlines():
        f = line.split()
        if f and f[0] == 'SPEAKER':
            tot[f[7]] = tot.get(f[7], 0.0) + float(f[4])
    return tot


def describe(p):
    """p: [T, 8] posteriors at 10 ms."""
    rows = []
    for c in range(p.shape[1]):
        x = p[:, c]
        above = (x > 0.5).nonzero().flatten()
        rows.append(dict(channel=c, max=round(float(x.max()), 4), frames_over_0_5=int(above.numel()),
                         seconds_over_0_5=round(above.numel() * 0.01, 2),
                         first_over_0_5_s=None if above.numel() == 0 else round(float(above[0]) * 0.01, 2)))
    counted = [r for r in rows if r['frames_over_0_5'] > 0]
    uncounted = [r for r in rows if r['frames_over_0_5'] == 0]
    return dict(channels=rows, counted=len(counted),
                weakest_counted=min(counted, key=lambda r: r['frames_over_0_5']) if counted else None,
                strongest_uncounted_max=max((r['max'] for r in uncounted), default=None))


def main():
    report = {}
    for lat in ('30.4', '1.04', '0.64', '0.32'):
        runs = {'A_cu13': OUT / f'nemo-official-cu13-ali-far-{lat}', 'B_cu12': OUT / f'nemo-official-cu12-ali-far-{lat}',
                'T28a_torch280': OUT / f'nemo-ali-far-{lat}'}
        preds = {k: load_preds(v) for k, v in runs.items()}
        uids = sorted(preds['A_cu13'])
        flips, margins = {}, {}
        for u in uids:
            d = {k: describe(preds[k][u]) for k in runs}
            margins[u] = {k: dict(counted=v['counted'], weakest_counted_frames=v['weakest_counted'] and v['weakest_counted']['frames_over_0_5'],
                                  weakest_counted_max=v['weakest_counted'] and v['weakest_counted']['max'],
                                  strongest_uncounted_max=v['strongest_uncounted_max']) for k, v in d.items()}
            if len({v['counted'] for v in d.values()}) > 1:
                flips[u] = {k: dict(**v, rttm_label_seconds={l: round(s, 2) for l, s in rttm_labels(runs[k] / 'rttm' / f'{u}.rttm').items()})
                            for k, v in d.items()}
                # where the extra stream is active in the stack that counts it, what the other stacks output there
                for k, v in d.items():
                    for r in v['channels']:
                        if r['frames_over_0_5'] and r['frames_over_0_5'] < 2000:
                            idx = (preds[k][u][:, r['channel']] > 0.5).nonzero().flatten()
                            lo, hi = int(idx[0]), int(idx[-1]) + 1
                            flips[u][k].setdefault('short_streams', []).append(dict(
                                channel=r['channel'], span_s=[round(lo * 0.01, 2), round(hi * 0.01, 2)],
                                same_channel_max_in_span_other_stacks={o: round(float(preds[o][u][lo:hi, r['channel']].max()), 4)
                                                                       for o in runs if o != k},
                                any_unused_channel_max_in_span_other_stacks={
                                    o: round(float(preds[o][u][lo:hi, [c['channel'] for c in describe(preds[o][u])['channels']
                                                                       if c['frames_over_0_5'] == 0] or [r['channel']]].max()), 4)
                                    for o in runs if o != k}))
        report[lat] = dict(recordings=len(uids), count_flips=flips, margins=margins)
        print(lat, 'flips', {u: {k: v['counted'] for k, v in f.items()} for u, f in flips.items()}, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
