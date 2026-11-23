"""Reference and prediction level rescores. Cluster uncertainty uses native meeting groups."""
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import json

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy.stats import spearmanr
from scipy.signal import correlate,fftconvolve
from scipy.linalg import solve_toeplitz
import soundfile as sf

from evaluation.io import read_jsonl,digest,load_audio
from evaluation.metrics import si_sdr
from experiments.reanalysis.census import OUT,METRICS,QUAL,read,mask,intervals,ns
from experiments.four_array_validation import words
from experiments.wolf_spatial import descriptors

ARC=METRICS/'independent_audit'
VAL=OUT/'validation'
MANIFEST=Path('results/manifests_20261122/sessions.jsonl')


def interval(g, num, den=None, group='group'):
    weights=g[den] if den else np.ones(len(g))
    sums=pd.DataFrame({'g':g[group],'n':g[num],'d':weights}).groupby('g').sum().to_numpy(float)
    n,d=sums.sum(0)
    draws=np.random.default_rng(20261123).integers(len(sums),size=(2000,len(sums)))
    boots=sums[draws].sum(1)
    ci=np.quantile(boots[:,0]/boots[:,1],[.025,.975]) if len(sums)>1 else (None,None)
    return dict(n=len(g),groups=len(sums),numerator=n,denominator=d,rate=n/d,low=ci[0],high=ci[1])


def failure(u):
    scopes={'seconds':pd.cut(u.speaker_total_duration,[0,10,30,60,120,np.inf],labels=['≤10','10–30','30–60','60–120','>120']),
            'turn_length':pd.cut(u.scored_duration,[0,1,2,5,10,np.inf]),'talkers':u.total_speakers,
            'concurrent':u.concurrent_speakers,'overlap':pd.cut(u.overlap_ratio.clip(0,1),[-.01,0,.25,.5,.75,1]),
            'overlap_seconds':pd.cut(u.overlap_duration,[-.01,0,.5,2,5,np.inf]),
            'appearance':np.select([u.first_appearance,u.gap.ge(30)],['first','return ≥30 s'],default='return <30 s')}
    rows=[]
    for name,values in scopes.items():
        for (ds,split,level),g in u.assign(level=values).groupby(['dataset','split','level'],observed=True):
            rows.append(dict(dataset=ds,split=split,factor=name,level=str(level),**interval(g,'utterance_miss')))
    pd.DataFrame(rows).to_csv(OUT/'failure_strata.csv',index=False)


def energy_asr(u):
    root=METRICS/'libricss_original_asr_test'
    ref={r['utterance_id']:r for r in read_jsonl(root/'inputs.jsonl')}
    raw={r['utterance_id']:r for r in read_jsonl(root/'predictions.jsonl')}
    signed=read(METRICS/'paper_qualification/spatialnet/test_complete.json')['files']
    records=[]
    for path in sorted((ARC/'spatialnet').glob('*.json')):
        previous=METRICS/'paper_qualification/spatialnet/test/10000'/path.name
        assert digest(previous)==signed[str(previous)]
        batch=read(path)
        assert read(previous)['rows']==batch['rows']
        for v in batch['rows']:
            uid=v['uid'];x=ref[uid];r=x['reference'];k=int(np.argmax(v['energy']))
            assert k==v['slot'] and v['source_sha256']==x['audio_sha256']
            options={'raw':raw[uid]['hypothesis'],'energy':v['hypotheses'][k],
                     'oracle':min(v['hypotheses'],key=lambda h:Levenshtein.distance(r,h))}
            base=Levenshtein.distance(r,options['raw'])
            for action,h in options.items():
                ops=Counter(o.tag for o in Levenshtein.editops(r,h))
                err=sum(ops.values())
                records.append(dict(utterance_id=x['manifest_utterance_id'],action=action,reference=' '.join(r),hypothesis=' '.join(h),
                                    WER=err/len(r),words=len(r),edits=err,I=ops['insert'],D=ops['delete'],S=ops['replace'],
                                    lexical_recovery=bool(base and not err),lexical_damage=bool(not base and err),
                                    selected_slot=k if action=='energy' else None,raw_source=str(root/'predictions.jsonl'),
                                    prediction_source=str(path),weight=batch['key']['weight']))
    frame=pd.DataFrame(records).merge(u[u.dataset.eq('libricss')][['utterance_id','session','ground_truth_speaker','recording','start','end','overlap_ratio','group','utterance_miss']],
                                     on='utterance_id',validate='many_to_one')
    assert len(frame)==4479*3 and not frame.duplicated(['utterance_id','action']).any()
    frame.to_csv(OUT/'libricss_asr.csv.gz',index=False)
    return {k:interval(g,'edits','words') for k,g in frame.groupby('action')}


def features(u):
    f=pd.DataFrame(read_jsonl(METRICS/'phasecoder_probe_all_test/predictions.jsonl'))
    f['correct_recomputed']=f.speaker.eq(f.predicted_speaker)
    assert (f.correct==f.correct_recomputed).all()
    left=f.merge(u[u.dataset.eq('notsofar')][['utterance_id','ground_truth_speaker','start','end','utterance_miss']],
                 on='utterance_id',validate='many_to_one')
    assert len(left)==len(f) and (left.ground_truth_speaker==left.speaker).all()
    left.to_csv(OUT/'feature_turns.csv.gz',index=False)
    p=f.pivot(index=['leakage_group','utterance_id'],columns='feature',values='correct')
    assert not p.isna().any().any()
    outcomes=(p.PhaseCoder.astype(int)*2+p.IPD.astype(int)).value_counts()
    bins=pd.cut(f.overlap_ratio.clip(0,1),[-.01,0,.25,.5,1],labels=['none','0–25%','25–50%','>50%'])
    rows=[]
    for (feature,b),g in f.assign(bin=bins).groupby(['feature','bin'],observed=True):
        rows.append(dict(feature=feature,overlap=b,**interval(g,'correct',group='leakage_group')))
    pd.DataFrame(rows).to_csv(OUT/'feature_overlap.csv',index=False)
    return {k:int(outcomes[i]) for i,k in enumerate(['neither','IPD_only','PhaseCoder_only','both'])}


def physical():
    wolf=[]
    for s in read_jsonl(MANIFEST):
        if s['dataset']!='wolf':
            continue
        rec=next(r for r in s['recordings'] if 'derived_view_of' in r)
        for off in range(0,rec['frames']-48000+1,48000*60):
            wav,sr=load_audio(rec,off/48000,off/48000+1)
            assert sr==48000 and wav.shape==(48000,8)
            wolf.extend(dict(session=s['session'],start_sample=off,rate=sr,**v) for v in descriptors(wav))
    frame=pd.DataFrame(wolf)
    old=pd.read_csv('results/tables/wolf_array_phase_features.csv')
    pd.testing.assert_frame_equal(frame,old,check_exact=False,rtol=1.e-7,atol=1.e-9)
    frame.to_csv(OUT/'wolf_pairs.csv.gz',index=False)
    roster={x['session']:x for x in read_jsonl(METRICS/'mcorec_roster/target_rosters.jsonl') if x['split']=='test'}
    rows=[]
    for sid,item in roster.items():
        p=METRICS/'mcorec_roster/predictions'/(sid+'.json')
        v=read(p)
        k=v['profiles']['baseline']['first_stop']
        rows.append(dict(session=sid,roster=item['target_participants'],count=k,source=str(p),sha256=digest(p)))
    assert len(rows)==67
    pd.DataFrame(rows).to_csv(OUT/'mcorec_rosters.csv',index=False)
    weights=read(VAL/'patse.json')
    angles=[]
    for v in weights['rooms']:
        room=v['room'];n=v['count'];j=v['index']
        r=read(METRICS/'four_model_validation/patse'/(room+('_single' if n==1 else '')+'_render.json'))
        xyz=np.asarray(r['positions'])-np.mean(r['microphones'],axis=0)
        az=np.degrees(np.arctan2(xyz[:,1],xyz[:,0]))
        angle=min((abs((a-az[j]+180)%360-180) for k,a in enumerate(az) if k!=j),default=None)
        angles.append(dict(room=room,count=n,target=j,nearest_deg=angle,noise_snr_db=r['achieved_noise_SNR_dB'],
                           raw=v['raw'],SI_SDR=v['cross'][j],gain=v['cross'][j]-v['raw'],correct=v['correct']))
    pd.DataFrame(angles).to_csv(OUT/'patse_directions.csv',index=False)
    # Fit the 512 causal taps independently on the permutation chosen for filtered SDR.
    acoustic=[]
    for scene in range(3):
        new=VAL/'arraydps'/f'scene{scene}'
        src=ARC/'arraydps'/new.name
        truth=np.load(new/'truth.npz')['ref']
        signal,rate=sf.read(new/'input.wav')
        archived,old_rate=sf.read(src/'input.wav')
        assert rate==old_rate==8000 and np.array_equal(signal,archived)
        assert np.array_equal(truth,np.load(src/'truth.npz')['ref'])
        assert read(new/'render.json')==read(src/'render.json')
        mix=signal[:,0]
        folder=(new if scene==0 else src)/'release_adapter'
        est=[sf.read(folder/f'trial0_reference_s{k}.wav')[0] for k in range(2)]
        def filtered(y,x):
            origin=len(y)-1
            auto=correlate(y,y,method='fft')[origin:origin+512]
            xy=correlate(x,y,method='fft')[origin:origin+512]
            proj=fftconvolve(y,solve_toeplitz(auto,xy))
            err=np.pad(x,(0,511))-proj
            return 10*np.log10(proj.dot(proj)/err.dot(err))
        for name,y in [('raw',[mix,mix]),('ArrayDPS',est)]:
            for metric,func in [('SI-SDR',si_sdr),('SDR512',filtered)]:
                mat=np.array([[func(a,b) for b in y] for a in truth])
                perm=max(permutations(range(2)),key=lambda q:mat[0,q[0]]+mat[1,q[1]])
                for j,k in enumerate(perm):
                    acoustic.append(dict(scene=scene,source=j,stream=k,action=name,metric=metric,value=mat[j,k]))
    pd.DataFrame(acoustic).to_csv(OUT/'array_sdr.csv',index=False)


def historical(u):
    hist=OUT/'historical_arrays'
    tracks=read('results/recovery_oracle/notsofar_sc_array/identity_mappings.json')
    turns=pd.read_csv(hist/'turns.csv.gz')
    native={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar'}
    changes=[]
    for sid,g in turns.groupby('session'):
        s=native[sid];mapping=tracks[sid]
        stage=METRICS/'notsofar_challenge_sc_nsd/test'/sid/mapping['rockfall']
        seg=intervals(read(stage/'profiles.json')['SC_initialized_NSD'])
        ann={x['utterance_id']:x for x in s['utterances']}
        scored=read(stage/'metrics.json')['spectral_clustering']['scored_uem']
        for row in g[g.rock_nsd_gain|g.rock_nsd_damage].itertuples():
            v=ann[row.utterance_id]
            a=max(v['start'],scored[0][0]);b=min(v['end'],scored[0][1])
            slots=defaultdict(list)
            for lo,hi,k in seg:
                if lo<ns(b) and hi>ns(a):
                    slots[k].append([max(ns(a),lo),min(ns(b),hi)])
            from evaluation.intervals import duration
            coverage={k:duration(ix)/(ns(b)-ns(a)) for k,ix in slots.items()}
            available=row.speaker in mapping['composed_rock_evaluation_map'].values()
            changes.append(dict(session=sid,utterance_id=row.utterance_id,event='gain' if row.rock_nsd_gain else 'damage',
                                mapped_on_rock=available,any_single_slot_half=max(coverage.values(),default=0)>=.5,
                                via_rock_sc=row.rock_sc_gain if row.rock_nsd_gain else row.rock_sc_damage,
                                overlap_ratio=row.overlap_ratio))
    d=pd.DataFrame(changes)
    assert d.event.value_counts().to_dict()=={'damage':1390,'gain':719}
    d.to_csv(hist/'mechanisms.csv.gz',index=False)


def main():
    u=pd.read_csv(OUT/'utterances.csv.gz')
    failure(u)
    asr=energy_asr(u)
    result=dict(asr=asr,feature_complementarity=features(u))
    physical()
    historical(u)
    (OUT/'observation_checks.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
