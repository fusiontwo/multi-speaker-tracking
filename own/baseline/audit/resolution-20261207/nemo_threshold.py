"""Check the release's exact 0.5 tie rule against every residual interval on both installations."""
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
from nemo.collections.asr.parts.utils.vad_utils import binarization_vectorized

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from nemo_posterior_prefix import read_state
from nemo_rttm_changes import events


def decode(p):
    n, m = p.shape
    result = np.zeros((n,m),bool)
    for k in range(m):
        seg = binarization_vectorized(p[:,k],dict(onset=.5,offset=.5,pad_onset=0,pad_offset=0,frame_length_in_sec=.01))
        for l,r in (seg*100).round().long().tolist():
            result[l:r,k] = True
    return result


def run():
    seconds=2
    reference=json.loads((here/'nemo-full-rttm.json').read_bytes())['controlled_a/controlled_b']
    n=seconds*100
    values={}
    for side in ('A','B'):
        pred,step,ids=read_state(side)
        values[side]=pred[:,:n].clone()
        del pred
    rows={}
    for j,uid in enumerate(ids):
        masks={}
        for side in ('A','B'):
            pred=values[side][j]
            mask=decode(pred)
            ticks=events(here/'nemo-full'/side/'rttm'/(uid+'.rttm'),0,seconds*1_000_000)
            observed=np.zeros_like(mask)
            for k in range(pred.shape[1]):
                active=0
                for t in range(n):
                    active+=ticks.get(t*10000,{}).get(f'speaker_{k}',0)
                    observed[t,k]=active>0
            np.testing.assert_array_equal(mask,observed)
            masks[side]=mask
        diff=np.argwhere(masks['A']!=masks['B'])
        assert len(np.unique(diff[:,0]))*10000==reference['meetings'][uid]['duration_us']['partition_diff']
        rows[uid]=[]
        b=values['B'][j].clone()
        for t,k in diff:
            rows[uid].append(dict(frame=int(t),speaker=int(k),
                posterior={side:values[side][j,t-1:t+2,k].tolist() for side in 'AB'},
                activity={side:masks[side][t-1:t+2,k].tolist() for side in 'AB'}))
            b[t,k]=values['A'][j,t,k]
        np.testing.assert_array_equal(decode(b),masks['A'])
    report=dict(checked_frames_per_meeting=n,checked_meetings=len(rows),
                scorer_function_sha256=hashlib.sha256(inspect.getsource(binarization_vectorized).encode()).hexdigest(),
                source='installed NeMo binarization_vectorized with the registered bypass configuration',
                matched_all_original_rttm_ticks=True, attribution=rows)
    (here/'nemo-threshold.json').write_text(json.dumps(report,indent=1)+'\n')


if __name__=='__main__':
    run()
