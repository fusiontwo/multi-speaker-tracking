"""Evaluate a context-based speaker decision at forced Oracle SAD restorations."""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(HERE.parents[1]))
from research_baseline.inference.run import lseend_context_activity

BASE = HERE.parents[1]/'.artifacts/outputs/lseend-paperfaithful-20261202'


def split(side, part):
    data, run = BASE/side/f'data-{part}', BASE/side/f'run-{part}-S5'
    speaker = dict(line.split() for line in (data/'utt2spk').read_text().splitlines())
    segments = [line.split() for line in (data/'segments').read_text().splitlines()]
    native = json.loads((run/'score.json').read_text())['oracle_sad']
    rows = []
    for rec, score in native['per_recording'].items():
        with h5py.File(run/'h5'/f'{rec}.h5') as f:
            post = f['T_hat'][:]
        with h5py.File(run/'oracle-sad'/f'{rec}.h5') as f:
            hyp = f['T_hat'][:].astype(bool)
        modified = lseend_context_activity(post,hyp)
        restore = hyp.any(1) & ~(post > .5).any(1)
        parts = [(speaker[u],float(a),float(b)) for u,r,a,b in segments if r==rec]
        names = sorted({s for s,_,_ in parts})
        ref = np.zeros((len(hyp)*10,len(names)),bool)
        for s,a,b in parts:
            ref[round(a*100):round(b*100),names.index(s)] = True
        counts = ref.reshape(len(hyp),10,-1).sum(1)
        def assigned(labels):
            matches = counts.T @ labels.astype('int64')
            i,j = linear_sum_assignment(-matches)
            return int(matches[i,j].sum())
        assert assigned(hyp)==score['correct'] and int(ref.sum())==score['total']
        rows.append(dict(recording=rec,denominator=int(ref.sum()),native_confusion=int(score['confusion']),
                         changed=int(np.any(hyp!=modified,axis=1).sum()),restored=int(restore.sum()),
                         correct_delta=assigned(modified)-assigned(hyp)))
    delta = sum(r['correct_delta'] for r in rows)
    return dict(native=native['DER_percent'],modified=native['DER_percent']-100*delta/sum(r['denominator'] for r in rows),
                meetings=rows)


if __name__=='__main__':
    result = {side:{part:split(side,part) for part in ('dev','test')} for side in ('A','B')}
    (HERE/'lseend-context.json').write_text(json.dumps(result,indent=2)+'\n')
