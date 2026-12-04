"""Match the completed Astra ten-turn panel and change only which original enrollment clips it receives."""
import hashlib,json
from study import KEY,ROOT,RID,SOURCES,csv,dump,keyhash,np,out,pd,read_details
from common.data_adapters.audio_features import circular,distance,unit
dst=out(2)/'astra_dose';dst.mkdir(exist_ok=True)
src=out(3)
if not (src/'astra_panel_complete.json').exists():raise SystemExit(0)
requests={(r['meeting_id'],r['utterance_id']):r for r in json.loads((src/'blind_requests.json').read_text())}
en=pd.read_csv(ROOT/'manifests/L/enrollment.csv')
targets=pd.read_csv(ROOT/'manifests/L/evaluation.csv').set_index(KEY)
sp=json.loads((SOURCES['Spatial']/'enrollment.json').read_text());vo=json.loads((SOURCES['Acoustic']/'enrollment.json').read_text())
da=read_details('Spatial');ve=read_details('Acoustic')
jobs=[];traces=[]
for p in sorted((src/'astra_context').glob('*_base10.json')):
    receipt=json.loads(p.read_text());mid,u=receipt['meeting_id'],receipt['utterance_id'];q=requests[mid,u]
    prior=en[en.meeting_id.eq(mid)].sort_values(['start_time','end_time','utterance_id'])
    assert prior.end_time.max()<=targets.loc[(mid,u),'start_time'] and not prior.utterance_id.eq(u).any()
    by={s:list(t.itertuples()) for s,t in prior.groupby('speaker')}
    assert {s:[r.text for r in rows] for s,rows in by.items()}==q['profile']
    for seed in [7,19]:
        for count in [1,3]:
            chosen={s:rr if count==3 else [min(rr,key=lambda r:keyhash('fixed three enrollment',seed,mid,s,r.utterance_id))] for s,rr in by.items()}
            ids={s:[r.utterance_id for r in rr] for s,rr in chosen.items()}
            prof={s:[r.text for r in chosen[s]] for s in q['profile']}
            txt=json.dumps(dict(enrollment=prof,previous_utterances=q['history'][-10:],current_utterance=q['text']),ensure_ascii=False)
            h=hashlib.sha256(txt.encode()).hexdigest()
            if count==3:assert receipt['content_sha256']==h
            else:jobs.append(dict(meeting_id=mid,utterance_id=u,condition='count1_seed'+str(seed),hash=h,content=txt,roster=list(prof),prior_turns=len(q['history'][-10:])))
            emb=unit(ve.loc[(mid,u),'embedding']);theta=da.loc[(mid,u),'doa_deg']
            ds={s:distance(theta,circular([sp[mid][s]['doa_by_utterance'][k] for k in kk])) for s,kk in ids.items()}
            cs={s:float(emb@unit(np.mean([unit(vo[mid][s]['embedding_by_utterance'][k]) for k in kk],axis=0))) for s,kk in ids.items()}
            traces.append(dict(meeting_id=mid,utterance_id=u,seed=seed,count=count,reference_ids=json.dumps(ids),prompt_hash=h,
                               spatial=min(ds,key=ds.get),acoustic=max(cs,key=cs.get)))
assert len(jobs)==94 and len(traces)==188
# Finish both seeds for each preselected meeting, ordered independently of output, outcome or cost.
jobs.sort(key=lambda r:(keyhash('Astra enrollment 20261204',r['meeting_id']),r['condition']))
dump(jobs,dst/'blind_requests.json');csv(pd.DataFrame(traces),dst/'blind_sv_and_refs.csv')
dump(dict(system=json.loads((src/'design.json').read_text())['system'],planned_calls=94,targets=47,reference_seeds=[7,19],
          scope='Same 47 hash-selected targets as the completed six-length panel; exactly the same target, unlabeled ten-turn context and candidate labels as its fresh three-reference condition. New calls vary enrollment only. Each reference is one of the original three, with identical IDs for L/S/V. Different service times can contribute sampling variability.',
          selection='Left to fixed order after the disagreement study; included subscription only. No charge fallback. All target-complete seed pairs averaged before meeting resampling.',
          source='NOTSOFAR public transcript; original frozen three references and their cached SRP/ECAPA features; no evaluation labels in requests.'),dst/'design.json')
