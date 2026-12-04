"""Inference-only extractor: no target identities, evaluation table or subgroup file."""
import json,sys
from pathlib import Path
from study import ROOT,KEY,SOURCES,RID,out,read_details,csv,pd,np
from common.data_adapters.audio_features import notsofar,load,distance,unit
views=pd.read_csv(ROOT/'manifests/S/evaluation.csv');text=pd.read_csv(ROOT/'manifests/L/evaluation.csv').set_index(KEY)
ling=pd.read_csv(out(4)/'blind_scores.csv').set_index(KEY)
sp=read_details('Spatial');ac=read_details('Acoustic')
en_s=json.loads((SOURCES['Spatial']/'enrollment.json').read_text());en_v=json.loads((SOURCES['Acoustic']/'enrollment.json').read_text())
arr=notsofar();records=[];preds=[];source=out(10)
for (mid,u),row in views.set_index(KEY).iterrows():
    key=(mid,u);r=sp.loc[key];v=ac.loc[key];angles=r.angular_distance;cos=v.cosine_similarity;closest=min(angles,key=angles.get);top=max(cos,key=cos.get)
    textrow=text.loc[key];wx=load([ROOT/'data'/path for path in json.loads(row.channels)],row.start_time,row.end_time)
    phat=arr.phat(wx);spec=arr.spectrum(phat);angle=int(np.argmax(spec));assert angle==r.doa_deg
    far=distance(arr.grid,angle)>15
    sectors=sorted(angles.values());av=sorted(cos.values(),reverse=True)
    three=[arr(part) for part in np.array_split(wx,3)]
    phi=np.exp(1j*np.deg2rad(three))
    grain=wx[:len(wx)//160*160,0].reshape(-1,160);power=(grain**2).mean(1)
    dynamic=10*np.log10((np.percentile(power,90)+1e-12)/(np.percentile(power,10)+1e-12))
    profile=en_v[mid][top];vectors=np.array([unit(q) for q in profile['embedding_by_utterance'].values()])
    hist=json.loads(textrow.history); raw=ling.loc[key]
    rec=dict(meeting_id=mid,utterance_id=u,duration=row.duration,log_duration=np.log1p(row.duration),
        words=len(textrow.text.split()),history_words=sum(len(t.split()) for t in hist),history_turns=len(hist),roster=len(cos),
        entropy=raw.entropy,agreement=raw.agreement,rank_variance=raw.rank_variance,candidate_count=raw.candidate_count,
        s_nearest=sectors[0],s_margin=sectors[1]-sectors[0],s_peak=spec[angle]/len(phat.ravel()),s_peak_gap=(spec[angle]-spec[far].max())/len(phat.ravel()),
        s_psr=(spec[angle]-spec[far].mean())/max(1e-9,spec[far].std()),s_stability=abs(phi.mean()),s_coherence=abs(phat).mean(),
        s_ref_stability=en_s[mid][closest]['resultant_length'],v_top=av[0],v_margin=av[0]-av[1],v_ref_stability=np.linalg.norm(vectors.mean(0)),v_energy_range_db=dynamic)
    records.append(rec);preds.append(dict(meeting_id=mid,utterance_id=u,spatial_scores=angles,voice_scores=cos))
csv(pd.DataFrame(records),source/'blind_features.csv')
(source/'candidate_scores.json').write_text(json.dumps(preds))
from study import dump
dump(dict(status='PARTIAL',expected_samples=len(records),processed_samples=len(records),failed_samples=0,verification_status='No target labels; full-channel DOA agrees with baseline for every observation',blocker='',next_action='Fit train meetings, calibrate dev meetings, test on eval'),source/'features_status.json')
