"""SPATEX 2-8 matched: why dITD differs from the authors on 14 of 500 scenes. The official GCC-PHAT ITD (src/helpers/utils.py:443-478)
is replicated up to its argmax; the top-two peak margin within the +-8-lag window is measured for every microphone pair of the
model output and the target, on the 14 differing scenes and on 60 agreeing ones.

    env/spatex-gpu/bin/python -I tools/spatex_itd_margins.py AUTHOR_PER_SCENE_CSV DIFFERING_IDS
"""
import csv, itertools, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
R = Path('/home/yereum/speech-official-XyMSS1/outputs/spatex-recovered-seed')
run = R/'table-default-batch-cuda/3_var_match/500'
data = R/'data/seg_2s/3_var_match'
author = {r['sample_id']: r for r in csv.DictReader(open(sys.argv[1]))}
ours = {}
for r in csv.DictReader(open(run/'per_scene/seg_2s/3_var_match/spatex_variable/per_sample.csv')):
    pass
def cc(sig1, sig2, fs=8000, max_delay_ms=1.0):  # official compute_itd_gccphat (src/helpers/utils.py:443-478) up to the argmax
    eps = torch.finfo(sig1.dtype).eps
    n = sig1.shape[-1] + sig2.shape[-1]; n_padded = 1 if n == 0 else 2**(n - 1).bit_length()
    S1, S2 = torch.fft.fft(sig1, n=n_padded, dim=-1), torch.fft.fft(sig2, n=n_padded, dim=-1)
    Rr = S1 * torch.conj(S2); Rr = Rr / (torch.abs(Rr) + eps)
    c = torch.fft.irfft(Rr, n=n_padded, dim=-1); m = int(fs * max_delay_ms / 1e3)
    return torch.cat((c[..., -m:], c[..., :m+1]), dim=-1)
def margins(x):  # per pair: argmax lag and (top1 - top2) / |top1|
    out = []
    for i, j in itertools.combinations(range(x.shape[0]), 2):
        v = cc(x[i:i+1], x[j:j+1])[0]
        top = torch.topk(v, 2)
        out.append(dict(pair=[i, j], lag=int(top.indices[0]) - 8, margin=float((top.values[0] - top.values[1]) / top.values[0].abs())))
    return out
def scene(k):
    out = torch.from_numpy(np.load(run/'waveforms'/f'{k}.npz')['output'].astype(np.float32))
    tgt, _ = sf.read(data/'target'/f'{k}.wav', dtype='float32'); tgt = torch.from_numpy(tgt.T.copy())
    n = int(json.loads((data/'meta'/f'{k}.json').read_text())['n_valid_mics'])
    return margins(out[:n]), margins(tgt[:n])
differing = sys.argv[2].split(',')
rest = [k for k in sorted(author) if k not in differing][:60]
def summary(keys):
    pm, tm = [], []
    for k in keys:
        p, t = scene(k); pm.append(min(x['margin'] for x in p)); tm.append(min(x['margin'] for x in t))
    return dict(scenes=len(keys), pred_min_margin_median=float(np.median(pm)), target_min_margin_median=float(np.median(tm)),
                pred_min_margin_below_0_01=int(sum(m < 0.01 for m in pm)), target_min_margin_below_0_01=int(sum(m < 0.01 for m in tm)))
print('differing', json.dumps(summary(differing)))
print('agreeing ', json.dumps(summary(rest)))
k = '000216'; p, t = scene(k)
print(k, 'pred', [(x['pair'], x['lag'], round(x['margin'], 4)) for x in p], 'target', [(x['pair'], x['lag'], round(x['margin'], 4)) for x in t])
