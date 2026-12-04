import itertools,re
from study import *
dst=out(2);master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv',keep_default_na=False)
d=master[master.evaluation_status.eq('included')]; sources={p.parent.name:p for p in (ROOT/'data').glob('*/*/*/MTG/*/gt_transcription.json')}
data=[];requests={};covers=[]
for mid,ev in d.groupby('meeting_id'):
    g=master[(master.meeting_id==mid)&master.exclusion_reason.isin(['enrollment','before_last_enrollment_end'])].sort_values(['start_time','end_time','utterance_id'])
    assert g.end_time.max()<=ev.start_time.min() and not set(g.utterance_id)&set(ev.utterance_id)
    gt=json.loads(sources[mid].read_text()); channels=json.loads(pd.read_csv(ROOT/'manifests/S/evaluation.csv').query('meeting_id==@mid').channels.iloc[0])
    for k,dose in [('count',k) for k in [1,2,3,5,10,'all']]+[('seconds',s) for s in [1,3,5,10,20]]:
        for seed in [7,19,31]:
            profile={}; ok=True
            for s,group in g.groupby('speaker_alias'):
                items=list(group.itertuples()); rng=np.random.default_rng(int(keyhash(seed,mid,s)[:16],16));rng.shuffle(items)
                if k=='count' and dose!='all' and len(items)<dose:ok=False;break
                if k=='seconds' and sum(r.duration for r in items)+1e-8<dose:ok=False;break
                taken=[];remain=dose
                for r in items:
                    if k=='count' and dose!='all' and len(taken)>=dose:break
                    if k=='seconds' and remain<1/16000:break
                    start=r.start_time;end=min(r.end_time,start+remain) if k=='seconds' else r.end_time
                    raw=gt[int(r.utterance_id[1:])];uid=keyhash(mid,r.utterance_id,start,end)[:24]
                    text=r.transcript if end>=r.end_time-1e-7 else ' '.join(w[0] for w in raw.get('word_timing',[]) if w[1]>=start-1e-8 and w[2]<=end+1e-8)
                    requests[uid]=dict(meeting_id=mid,utterance_id=r.utterance_id,start_time=start,end_time=end,channels=channels,text=text,full=end>=r.end_time-1e-7)
                    taken.append(uid)
                    if k=='seconds':remain-=end-start
                profile[s]=taken
            covers.append(dict(meeting_id=mid,axis=k,dose=dose,seed=seed,n=len(ev),covered=ok))
            if ok:data.append(dict(meeting_id=mid,axis=k,dose=dose,seed=seed,profile=profile))
dump(data,dst/'profiles.json');dump(requests,dst/'blind_reference_requests.json');csv(pd.DataFrame(covers),dst/'coverage.csv')
print(len(data),'covered meeting settings;',len(requests),'unique reference intervals')
dump(dict(status='PARTIAL',expected_samples=len(d),processed_samples=len(d),failed_samples=0,verification_status='Causal references verified; full rosters, 3 seeds and count/time coverage recorded for all targets',blocker='',next_action='Extract cached S/V features and infer text from the same reference IDs'),dst/'prepare_status.json')
