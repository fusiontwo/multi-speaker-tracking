"""Independent high-dose panel using unused earlier references from AMI and ICSI."""
from study import *
dst=out(2)/'external';dst.mkdir(exist_ok=True)
targets=pd.read_csv(out(8)/'private_reference.csv').query("phase=='evaluation'")
pool=pd.read_csv(out(8)/'non_evaluation_reference_pool.csv')
assert not set(map(tuple,pool[KEY].values))&set(map(tuple,targets[KEY].values))
blind={(r['meeting_id'],r['utterance_id']):r for r in json.loads((out(8)/'language_requests.json').read_text())}
coverage=[];profiles=[];windows={};refs=pool.set_index(KEY).text.to_dict();requests=[]
for mid,g in targets.groupby('meeting_id'):
    store=pool[pool.meeting_id==mid];roster=int(g.num_speakers.iloc[0])
    for r in g.itertuples():
        previous=store[store.end_time<=r.start_time].sort_values(['start_time','end_time','utterance_id'])
        available=previous.groupby('speaker').size()
        minimum=int(available.min()) if len(available)==roster else 0
        coverage.append(dict(dataset=r.dataset,meeting_id=mid,utterance_id=r.utterance_id,min_reference_count=minimum))
        if minimum<10:continue
        windows[mid,r.utterance_id]=dict(meeting_id=mid,utterance_id=r.utterance_id,start_time=r.start_time,end_time=r.end_time)
        for seed in [7,19,31]:
            ref_order={}
            for s,a in previous.groupby('speaker'):
                ref_order[s]=sorted(list(a.utterance_id),key=lambda uid:keyhash(seed,mid,s,uid))
                for q in a.itertuples():windows[mid,q.utterance_id]=dict(meeting_id=mid,utterance_id=q.utterance_id,start_time=q.start_time,end_time=q.end_time)
            for n in ['1','2','3','5','10','all']:
                pp={s:arr if n=='all' else arr[:int(n)] for s,arr in ref_order.items()}
                condition=f'external-count-{n}-seed{seed}'
                profiles.append(dict(dataset=r.dataset,meeting_id=mid,utterance_id=r.utterance_id,condition=condition,dose=n,seed=seed,profile=pp))
                request=blind[mid,r.utterance_id]
                requests.append(dict(condition=condition,meeting_id=mid,utterance_id=r.utterance_id,profile={s:[refs[mid,u] for u in arr] for s,arr in pp.items()},history=request['history'],text=request['text']))
csv(pd.DataFrame(coverage),dst/'coverage.csv');csv(pd.DataFrame(windows.values()),dst/'blind_audio.csv')
dump(profiles,dst/'profiles.json');dump(sorted(requests,key=lambda r:keyhash(SEED,r['meeting_id'],r['utterance_id'],r['condition'])),dst/'language_requests.json')
