"""Attribute native slot time on every retained hypothesis without changing any decision."""
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SOURCE=ROOT/'audit/nemo-phase-followup/section6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def us(x):return int((Decimal(str(x))*1000000).to_integral_value())
def intervals(path,lo,hi):
    a=[]
    for line in Path(path).read_text().splitlines():
        fields=line.split()
        if fields and fields[0]=='SPEAKER':
            t=us(fields[3]);l=max(lo,t);r=min(hi,t+us(fields[4]))
            if r>l:a.append((l,r,fields[7]))
    return a
def active(seg,edges):
    names=sorted({s for _,_,s in seg})
    d=np.zeros((len(edges),len(names)),np.int64)
    pos={int(t):i for i,t in enumerate(edges)};col={s:i for i,s in enumerate(names)}
    for l,r,s in seg:
        d[pos[l],col[s]]+=1;d[pos[r],col[s]]-=1
    return names,d.cumsum(0)[:-1]>0
def optimum(m):
    if 0 in m.shape:return 0
    a,b=linear_sum_assignment(-m)
    return int(m[a,b].sum())
def measure(ref,hyp,lo,hi):
    edges=np.array(sorted({lo,hi,*(t for a,b,_ in ref+hyp for t in (a,b))}),np.int64);w=np.diff(edges)
    rn,r=active(ref,edges);hn,h=active(hyp,edges)
    nr=r.sum(1);nh=h.sum(1);common=(r.T*w)@h
    best=optimum(common)
    silence=(w*(nr==0))@h
    single=(r.T*(w*(nr==1)*(nh==1)))@h
    parallel=(r.T*(w*(nr==1)*(nh>1)))@h
    overlap=(w*(nr>=2))@h
    slot=w@h
    assert np.array_equal(slot,silence+single.sum(0)+parallel.sum(0)+overlap)
    extra=[i for i in range(len(hn)) if len(hn)>len(rn) and optimum(np.delete(common,i,axis=1))==best]
    missing=[i for i in range(len(rn)) if len(rn)>len(hn) and optimum(np.delete(common,i,axis=0))==best]
    unique=(w*(nh==0)*(nr==1))@r
    return dict(references=rn,slots=hn,common_us=common.tolist(),slot_activity_us=slot.tolist(),
                ref_silence_us=silence.tolist(),one_ref_one_slot_us=single.tolist(),one_ref_multiple_slots_us=parallel.tolist(),
                multiple_refs_us=overlap.tolist(),solo_ref_no_hyp_us=unique.tolist(),could_be_unmatched_slot=extra,
                could_be_unmatched_reference=missing,components_us=[int(w@nr),int(w@np.maximum(nr-nh,0)),
                int(w@np.maximum(nh-nr,0)),int(w@np.minimum(nr,nh))-best])
def controls():
    r=[(0,10,'u'),(10,20,'v')]; complete=[(0,10,'a'),(10,20,'b')]
    assert measure(r,complete,0,24)['components_us']==[20,0,0,0]
    a=measure(r,complete+[(20,24,'c')],0,24)
    assert a['could_be_unmatched_slot']==[2] and a['ref_silence_us'][2]==4
    a=measure([(0,12,'u')],[(0,6,'a'),(6,12,'b')],0,12)
    assert a['could_be_unmatched_slot']==[0,1] and a['one_ref_one_slot_us']==[[6,6]]
    a=measure(r,complete+[(0,4,'c')],0,24)
    assert a['one_ref_multiple_slots_us'][0]==[4,0,4] and a['could_be_unmatched_slot']==[2]
    a=measure(r,[(0,20,'a')],0,20)
    assert a['could_be_unmatched_reference']==[0,1] and a['one_ref_one_slot_us']==[[10],[10]]
def main():
    controls(); data=json.loads((SOURCE/'rescore.json').read_bytes())
    f=SOURCE/'recordings.csv';assert sha(f)==data['recordings_csv_sha256']
    groups={};manifests={}
    rows=list(csv.DictReader(f.open()))
    assert len(rows)==len({(r['condition'],r['side'],r['uid']) for r in rows})==1680
    tmp=HERE/'slot-activity.pending.gz'
    with gzip.open(tmp,'wt',encoding='utf8') as out:
        for r in rows:
            key=(r['condition'],r['side']);folder=ROOT/data['conditions'][key[0]]['runs'][key[1]]['run']
            if key not in manifests:
                files=[json.loads(s) for s in (folder/'audio.jsonl').read_text().splitlines()]
                manifests[key]={Path(x['audio_filepath']).stem:x for x in files}
            item=manifests[key][r['uid']];ref=Path(item['rttm_filepath']);hyp=folder/'rttm'/(r['uid']+'.rttm')
            assert sha(ref)==r['ref_sha256'] and sha(hyp)==r['rttm_sha256']
            lo=us(item['offset']);hi=lo+us(item['duration'])
            q=measure(intervals(ref,lo,hi),intervals(hyp,lo,hi),lo,hi)
            nr,nh=len(q['references']),len(q['slots']);assert (nr,nh)==(int(r['ref_speakers']),int(r['hyp_speakers']))
            for v,k in zip(q['components_us'],('reference_s','miss_s','false_alarm_s','confusion_s'),strict=True):
                assert abs(v/1e6-float(r[k]))<.0001,(key,r['uid'],k,v,r[k])
            stat=groups.setdefault('/'.join(key),dict(recordings=0,over=0,under=0,correct=0,
                over_with_unique_unmatched_set=0,over_with_pure_silence_slot=0,
                over_all_unmatched_candidates_have_solo_ref_activity=0,
                over_with_parallel_solo_ref_activity_in_every_candidate=0,under_shared_slot_on_separate_solo_refs=0))
            stat['recordings']+=1;stat['over' if nh>nr else 'under' if nh<nr else 'correct']+=1
            ex=q['could_be_unmatched_slot']
            if nh>nr:
                assert len(ex)>=nh-nr
                stat['over_with_unique_unmatched_set']+=len(ex)==nh-nr
                stat['over_with_pure_silence_slot']+=any(q['ref_silence_us'][i]==q['slot_activity_us'][i] for i in ex)
                arr=np.asarray(q['one_ref_one_slot_us'])+np.asarray(q['one_ref_multiple_slots_us'])
                stat['over_all_unmatched_candidates_have_solo_ref_activity']+=all(arr[:,i].sum()>0 for i in ex)
                stat['over_with_parallel_solo_ref_activity_in_every_candidate']+=all(sum(s[i] for s in q['one_ref_multiple_slots_us'])>0 for i in ex)
            if nh<nr:
                stat['under_shared_slot_on_separate_solo_refs']+=any(sum(s[i]>0 for s in q['one_ref_one_slot_us'])>=2 for i in range(nh))
            out.write(json.dumps(dict(condition=key[0],side=key[1],uid=r['uid'],reference_sha256=r['ref_sha256'],
                     hypothesis_sha256=r['rttm_sha256'],**q),separators=(',',':'))+'\n')
    target=HERE/'slot-activity.jsonl.gz';tmp.replace(target)
    total={k:sum(v[k] for v in groups.values()) for k in next(iter(groups.values()))}
    dest=HERE/'slot-summary.pending';dest.write_text(json.dumps(dict(groups=groups,total=total,source=sha(f),per_recording=sha(target)),indent=2)+'\n')
    dest.replace(HERE/'slot-summary.json');print(total,flush=True)
if __name__=='__main__':main()
