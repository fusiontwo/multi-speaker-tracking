"""Independent frame-counting DER with the official evaluation grid: the release's KaldiDiarizationDataset truncates each
recording to a whole number of 100 ms frames (data_len = int(int(reco2dur*8000/80)/10)*10, diarization_dataset.py:67-75)
and builds labels on the audio cut there. No package or official code is imported; numpy/scipy/h5py only.
"""
import json
import sys
from decimal import Decimal
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path('/home/yereum/speech-official-XyMSS1')
split, work, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
rttm_dir = ROOT / 'src/ami/only_words/rttms' / split
result = {}
for run in (f'lseend-native-{split}', f'lseend-native-independent-{split}'):
    rd = ROOT / 'outputs' / run
    reco2dur = dict(line.split() for line in (rd / 'reco2dur').read_text().splitlines())
    tot = dict(total=0, miss=0, fa=0, conf=0, correct=0)
    per = {}
    for uid, dur in reco2dur.items():
        n = int(int(float(dur) * 8000 / 80) / 10) * 10  # 10 ms frames on the 100 ms grid; audio cut at n*80 samples
        lines = (rttm_dir / (uid + '.rttm')).read_text().splitlines()
        spk = sorted({line.split()[7] for line in lines})
        R = np.zeros((n, len(spk)), dtype=np.int8)
        for line in lines:
            f = line.split()
            st = float(f[3]); et = float(Decimal(f[3]) + Decimal(f[4]))
            R[int(np.rint(st * 8000 / 80)):int(np.rint(et * 8000 / 80)), spk.index(f[7])] = 1
        with h5py.File(rd / f'{uid}.h5', 'r') as h:
            H = np.repeat((h['T_hat'][:] > 0.5).astype(np.int8), 10, axis=0)
        L = max(len(R), len(H))
        R = np.pad(R, ((0, L - len(R)), (0, 0))); H = np.pad(H, ((0, L - len(H)), (0, 0)))
        nr, ns = R.sum(1).astype(np.int64), H.sum(1).astype(np.int64)
        co = R.T.astype(np.int64) @ H.astype(np.int64)
        ri, ci = linear_sum_assignment(-co)
        d = dict(total=int(nr.sum()), miss=int(np.maximum(nr - ns, 0).sum()), fa=int(np.maximum(ns - nr, 0).sum()),
                 correct=int(co[ri, ci].sum()))
        d['conf'] = int(np.minimum(nr, ns).sum()) - d['correct']
        per[uid] = d
        for k in tot:
            tot[k] += d[k]
    result[run] = dict(totals=tot, DER_percent=100 * (tot['miss'] + tot['fa'] + tot['conf']) / tot['total'], per_meeting=per)
(out / f'independent_truncated_{split}.json').write_text(json.dumps(result, indent=1) + '\n')
print(json.dumps({k: (v['DER_percent'], v['totals']) for k, v in result.items()}, indent=1))
