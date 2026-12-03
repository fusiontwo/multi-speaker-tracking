"""Independent, waveform-level NumPy re-score, followed by the preregistered strata."""
from collections import Counter
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OVERLAP = {0,5,10,15}
ARMS = ('original','sham','low','high')
MODELS = ('85.pt','hold3')


def load(path):
    return json.loads(path.read_bytes())


def digest(array):
    return hashlib.sha256(array.tobytes(order='C')).hexdigest()


def scores(wave, refs):
    y = wave[0,0].astype(np.float64)
    t = refs[:,0].astype(np.float64)
    eps = np.finfo(np.float64).eps
    proj = t * ((np.sum(t*y,axis=1)+eps)/(np.sum(t*t,axis=1)+eps))[:,None]
    return 10*np.log10((np.sum(proj*proj,axis=1)+eps)/(np.sum((proj-y)**2,axis=1)+eps))


def winner(x):
    best = np.flatnonzero(x == np.max(x))
    return int(best[0]) if len(best)==1 else -1


def verify(folder):
    roster = load(folder/'roster.json')
    reference = load(ROOT/'evidence/inputs/spatex-fixed4-direction-controls.json')['sets']['unseen']
    crop = load(HERE.parent/'attempt-001/roster.json')
    runs = load(folder/'run.json')
    resources = load(folder/'resources.json')
    assert runs['design_sha256']==hashlib.sha256((HERE/'PREREG.md').read_bytes()).hexdigest()
    assert runs['runner_sha256']==hashlib.sha256((HERE/'experiment.py').read_bytes()).hexdigest()
    assert runs['affinity']==[8,9] and not resources['cuda_initialized'] and resources['completed']==256
    assert resources['cgroup_peak_bytes']<=runs['memory_max_bytes'] and runs['swap_max_bytes']==0
    assert roster['overlap']==0 and (roster['train_speakers'],roster['test_speakers'])==(251,40)
    rows = [json.loads(line) for line in (folder/'scores.jsonl').read_text().splitlines()]
    index = {(r['model'],r['scene'],r['arm'],r['cue']):r for r in rows}
    assert list(index)==list(product(MODELS,range(16),ARMS,(0,1))) and len(rows)==len(index)==256
    tolerance, old_delta, max_delta = 1e-8, 0., 0.
    details=[]
    for i,s in enumerate(roster['rows']):
        original=np.load(folder/f'scene-{i:02d}-mixture.npy')
        pristine=np.load(folder/f'scene-{i:02d}-images.npy')
        assert original.shape==(1,4,16000) and pristine.shape==(3,4,16000)
        assert digest(original)==s['mixture_sha256']==reference['scenes'][i]['mixture_sha256']
        assert np.array_equal(original[0],(pristine[0]+pristine[1])+pristine[2])
        assert [digest(x) for x in pristine]==s['full_image_sha256']==crop['rows'][i]['full_image_sha256']
        assert s['prior_crop']==(i in OVERLAP) and s['samples']==16000
        for k in ('seed','azimuths_deg','speaker_ids','source_utterances','cue_sha256','enrollment_sha256','mask_sha256','mic_xyz_sha256'):
            assert s[k]==crop['rows'][i][k]
        power=np.mean(pristine[:,0].astype('float64')**2,axis=1)
        for arm in ARMS:
            meta=s['arms'][arm]
            gain=1 if arm in ('sham','original') else math.sqrt(power[0]/power[1])*10**((9 if arm=='high' else -9)/20)
            assert math.isclose(gain,meta['gain'],rel_tol=1e-12)
            refs=pristine.copy()
            refs[1]*=np.float32(gain)
            mix=original if arm=='original' else ((refs[0]+refs[1])+refs[2])[None]
            assert digest(mix)==meta['mixture'] and [digest(x) for x in refs]==meta['references']
            assert arm not in ('original','sham') or np.array_equal(mix,original)
            realized=np.mean(refs[:,0].astype('float64')**2,axis=1)
            np.testing.assert_allclose(realized,meta['power_mic0'],atol=0,rtol=1e-12)
            if arm in ('low','high'):
                assert abs(10*np.log10(realized[1]/realized[0])-(9 if arm=='high' else -9))<1e-5
            baseline=scores(mix,refs)
            np.testing.assert_allclose(baseline,meta['mix_si_snr'],atol=tolerance,rtol=0)
            for model in MODELS:
                rec=dict(scene=i,marker='prior_crop' if i in OVERLAP else 'disjoint',model=model,arm=arm,
                         global_loudest=int(np.argmax(realized)), mixture_margin_db=float(baseline[1]-baseline[0]))
                for j in (0,1):
                    row=index[model,i,arm,j]
                    wave=np.load(folder/f'{model}-{i:02d}-{arm}-cue{j}.npy')
                    assert wave.shape==mix.shape and digest(wave)==row['output_sha256']
                    assert row['mixture_sha256']==digest(mix) and row['reference_sha256']==meta['references']
                    assert row['prior_crop']==s['prior_crop'] and row['cue_sha256']==s['cue_sha256'][j]
                    score=scores(wave,refs)
                    delta=float(np.abs(score-row['si_snr']).max())
                    max_delta=max(max_delta,delta)
                    assert delta<tolerance
                    np.testing.assert_allclose(score-baseline,row['si_snri'],atol=tolerance,rtol=0)
                    if arm=='sham':
                        assert row['output_sha256']==index[model,i,'original',j]['output_sha256']
                    if model=='85.pt' and arm=='original':
                        old=reference['results'][model]['rows'][i]['arms'][('target','int1')[j]]['si_snr_db']
                        old_delta=max(old_delta,float(np.abs(score-old).max()))
                        assert old_delta<0.01 and winner(np.asarray(old[:2]))==winner(score[:2])
                    rec[f'pair{j}']=winner(score[:2])
                    rec[f'top3_{j}']=winner(score)
                    rec[f'margin{j}_db']=float(score[1]-score[0])
                    rec[f'target_gain{j}_db']=float(score[j]-baseline[j])
                rec['cue_switch_db']=rec['margin1_db']-rec['margin0_db']
                rec['joint_handoff']=rec['pair0']==0 and rec['pair1']==1
                details.append(rec)
    assert len({r['mixture_sha256'] for r in rows})==48
    with (folder/'scene-table.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    summaries={}
    groups={'disjoint12':set(range(16))-OVERLAP,'all16':set(range(16)),'overlap4':OVERLAP}
    for name,ids in groups.items():
        cohort={'ids':sorted(ids),'models':{}}
        for model in MODELS:
            byarm={k:[r for r in details if r['model']==model and r['scene'] in ids and r['arm']==k] for k in ARMS}
            arms={}
            for k,items in byarm.items():
                assert len(items)==len(ids)
                arms[k]=dict(mean_cue_switch_margin_db=fmean(r['cue_switch_db'] for r in items),
                             joint_handoffs=sum(r['joint_handoff'] for r in items),
                             mean_requested_si_snri_db=fmean(r[f'target_gain{j}_db'] for r in items for j in (0,1)))
            totals={}
            for conflict in (True,False):
                counts=Counter()
                for k,louder in [('low',0),('high',1)]:
                    j=1-louder if conflict else louder
                    for r in byarm[k]:
                        pair=r[f'pair{j}']; top=r[f'top3_{j}']
                        counts.update(n=1,requested=int(pair==j),louder=int(pair==louder),pair_tie=int(pair<0),
                                      requested_top3=int(top==j),louder_member_top3=int(top==louder),third_top3=int(top==2),
                                      top3_tie=int(top<0),global_loudest_top3=int(top==r['global_loudest']))
                assert counts['n']==len(ids)*2
                totals['conflict' if conflict else 'concordant']=dict(counts)
            fixed={}
            for j in (0,1):
                pairs=list(zip(byarm['low'],byarm['high'],strict=True))
                assert all(lo['scene']==hi['scene'] for lo,hi in pairs)
                fixed[f'cue{j}']=dict(n=len(pairs),switch0to1=sum(lo[f'pair{j}']==0 and hi[f'pair{j}']==1 for lo,hi in pairs),
                                     mean_high_minus_low_margin_db=fmean(hi[f'margin{j}_db']-lo[f'margin{j}_db'] for lo,hi in pairs))
            cohort['models'][model]=dict(arms=arms,trials=totals,fixed_cue=fixed)
        summaries[name]=cohort
    out=dict(verified=True,forwards=256,sham_output_matches=64,original_release_comparisons=32,
             numpy_max_abs_score_delta_db=max_delta,archived_release_max_abs_score_delta_db=old_delta,groups=summaries)
    tmp=folder/'summary.json.pending';tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');tmp.replace(folder/'summary.json')
    print('Verified 256 full-waveform forwards, 64 unity shams and 32 archived release comparator forwards.',flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]).resolve())
