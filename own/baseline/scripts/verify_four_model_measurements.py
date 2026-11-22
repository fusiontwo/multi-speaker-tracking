"""Independently recheck closed evaluation ledgers, including permutation-optimal lexical errors."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from evaluation.io import digest,read_jsonl
from experiments.four_beyond_validation import aggregate
from scripts.serial_experiments import save

ROOT=Path('results/metrics/four_model_validation')
def read(p):return json.loads(Path(p).read_text())

def edits(ref,hyp):
    r,h=ref.split(),hyp.split()
    previous=list(range(len(h)+1))
    for i,w in enumerate(r,1):
        current=[i]
        for j,v in enumerate(h,1):
            current.append(min(previous[j]+1,current[j-1]+1,previous[j-1]+(w!=v)))
        previous=current
    return previous[-1]

def cp(ref,hyp):
    left=list(ref.values());right=list(hyp.values());size=max(len(left),len(right))
    left+=['']*(size-len(left));right+=['']*(size-len(right))
    cost=np.array([[edits(a,b) for b in right] for a in left])
    a,b=linear_sum_assignment(cost)
    return int(cost[a,b].sum())

def main():
    p=ROOT/'patse';trained=read(p/'selected.json');assert digest(trained['weight'])==trained['sha256']
    items=read_jsonl(p/'targets.jsonl');assert len(items)==36 and len({x['room'] for x in items})==12
    metrics=read(p/'test.json')
    for n,m in metrics['groups'].items():
        g=[r for r in items if r['speakers']==int(n)]
        assert sum(np.argmax(r['cross_reference_SI_SDR'])==r['target_slot'] for r in g)==m['correct_id']
        for k in ('raw','output','raw_estoi','output_estoi'):np.testing.assert_allclose(np.mean([r[k] for r in g]),m[k],atol=1e-12)
    pa=read(p/'transfer/asr_rows.json');ps=read(p/'transfer/asr.json')
    for action in ('raw','target'):
        error=sum(edits(r['transcript'],r[action]['hyp']) for r in pa)
        assert error==ps['scores'][action]['errors'] and sum(len(r['transcript'].split()) for r in pa)==ps['scores'][action]['length']
    b=ROOT/'beyond';bs=read(b/'summary.json')
    for split,profiles in bs.items():
        rows=[read(f) for f in sorted((b/split).glob('*/score.json'))]
        for profile,stats in profiles.items():
            v=aggregate([r[profile] for r in rows])
            for k in stats:np.testing.assert_allclose(v[k],stats[k],rtol=1e-10,atol=1e-10)
    a=ROOT/'arraydps';plan=read(a/'protocol.json');expected=read(a/'summary.json');count=0
    for i,c in enumerate(plan['cases']):
        d=a/f'case_{i:02d}';r=read(d/'score.json');run=read(d/'separator/run.json')
        assert r['protocol']==digest(a/'protocol.json') and r['receipt']==digest(d/'separator/run.json')
        assert run['checkpoint_sha256']==plan['weights'] and run['steps']==400 and run['trials']==1
        assert run['session']==c['session'] and run['recording']==c['recording'] and run['start']==c['start'] and run['duration']==c['duration']
        assert run['channels']==[0,1,2] and run['measurements'][0]['seed']==2026 and run['num_sources']==2
        length=sum(len(x.split()) for x in c['ref'].values())
        for v in r['scores'].values():
            z=v['score']
            assert cp(c['ref'],v['hyp'])==z['errors']==z['insertions']+z['deletions']+z['substitutions'] and length==z['length']
            count+=1
    assert count==108 and sum(x['crops'] for x in expected.values())==36
    f=ROOT/'phasecoder';fs=read(f/'summary.json');frames=read_jsonl(f/'frames.jsonl')
    solo=[r for r in frames if r['num_active']==1];az=[r['azimuth_error'] for r in solo if r['azimuth_error'] is not None]
    assert len(frames)==fs['frames'] and len(az)==fs['azimuth_finite'] and len(solo)==fs['single_active']
    np.testing.assert_allclose(np.mean(az),fs['azimuth_conditional_MAE_deg'])
    save(ROOT/'independent_rescore.json',dict(patse_waveform_targets=len(items),patse_lexical_arms=len(pa)*2,
        beyond_session_profiles=2*sum(len(list((b/split).glob('*/score.json'))) for split in bs),
        array_crop_actions=count,array_score_check='Independent word-level dynamic programming, padded stream matrix and minimum-cost Hungarian assignment. I+D+S equals total per arm.',
        phasecoder_label_frames=len(frames),weights_validated=trained['sha256'],code_sha256=digest(__file__)))
if __name__=='__main__':main()
