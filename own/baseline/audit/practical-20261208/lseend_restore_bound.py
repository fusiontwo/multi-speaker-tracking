"""Bound any gain from choosing a different speaker only on official SAD argmax restorations."""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

here = Path(__file__).resolve().parent
root = here.parents[1]


def split(side, part):
    base = root/'.artifacts/outputs/lseend-paperfaithful-20261202'/side
    data, run = base/f'data-{part}',base/f'run-{part}-S5'
    source = dict(l.split() for l in (data/'utt2spk').read_text().splitlines())
    starts = [l.split() for l in (data/'segments').read_text().splitlines()]
    native = json.loads((run/'score.json').read_text())['oracle_sad']
    total = correct = bound = restores = 0
    for rec, score in native['per_recording'].items():
        with h5py.File(run/'h5'/f'{rec}.h5') as f:
            post = f['T_hat'][:]
        with h5py.File(run/'oracle-sad'/f'{rec}.h5') as f:
            hyp = f['T_hat'][:].astype(bool)
        restore = ~(post>.5).any(1) & hyp.any(1)
        assert np.all(hyp[restore].sum(1)==1)
        segments = [(source[uid],float(a),float(b)) for uid,r,a,b in starts if r==rec]
        names = sorted({s for s,_,_ in segments})
        ref = np.zeros((len(hyp)*10,len(names)),bool)
        for s,a,b in segments:
            ref[round(a*8000/80):round(b*8000/80),names.index(s)] = True
        counts = ref.reshape(len(hyp),10,-1).sum(1)
        matches = counts[~restore].T @ hyp[~restore].astype('int64')
        i,j = linear_sum_assignment(-matches)
        # Relax the global speaker assignment on restored frames; thus an upper bound for every reassignment.
        ceiling = int(matches[i,j].sum() + counts[restore].max(1).sum())
        assert ceiling >= score['correct'] and ref.sum()==score['total']
        total += score['total']
        correct += score['correct']
        bound += ceiling
        restores += restore.sum()
    gain = 100*(bound-correct)/total
    return dict(recordings=len(native['per_recording']),restored_rows=int(restores),reference_speaker_frames=total,
                native_DER=native['DER_percent'],max_possible_gain_pp=gain,
                minimum_possible_DER=native['DER_percent']-gain)


if __name__=='__main__':
    result = {f'{side}-{part}':split(side,part) for side in ('A','B') for part in ('test','dev')}
    (here/'lseend-restore-bound.json').write_text(json.dumps(result,indent=2)+'\n')
