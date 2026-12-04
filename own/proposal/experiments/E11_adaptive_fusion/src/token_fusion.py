"""Combine the observed local Qwen posterior with fixed, validation-calibrated S/V scores."""
from scipy.special import softmax
from study import *

file=out(10)/'language_token_scores.csv'
if not file.is_file():raise SystemExit(0)
p=pd.read_csv(file,keep_default_na=False)
p=p[p.model.eq('Qwen')&p.complete.astype(str).str.lower().eq('true')].copy()
if p.empty:raise SystemExit(0)
features={(r['meeting_id'],r['utterance_id']):r for r in json.loads((out(10)/'candidate_scores.json').read_text())}
cfg=json.loads((out(11)/'policy_config.json').read_text())
d=aligned().set_index(KEY)
entries=[]
for r in p.itertuples():
    k=r.meeting_id,r.utterance_id;scores=features[k];ps=json.loads(r.candidate_probabilities);roster=sorted(ps)
    assert set(roster)==set(scores['voice_scores'])==set(scores['spatial_scores'])
    sv=(softmax([-scores['spatial_scores'][s]/cfg['spatial_temp'] for s in roster])+softmax([scores['voice_scores'][s]/cfg['voice_temp'] for s in roster]))/2
    pv=np.array([ps[s] for s in roster])
    entries.append(dict(meeting_id=k[0],utterance_id=k[1],split=r.split,roster=roster,sv=sv,l=pv,
                        raw=r.response,truth=d.loc[k,'speaker'],confidence=sv.max()))
def run_case(r,w,t):
    call=(w>0 and r['confidence']<=t)
    a=(1-w)*r['sv']+w*r['l'] if call else r['sv']
    return r['roster'][np.argmax(a)],call
dev=[r for r in entries if r['split']=='dev_set'];test=[r for r in entries if r['split']=='eval_set']
policies=[('SV uniform',0,1),('SV + native Qwen uniform',1/3,1)]
# The same 12 predeclared dev targets (three per dev meeting) used by the prompt study.
expected=set()
for m,g in d[d.split.eq('dev_set')].reset_index().groupby('meeting_id'):
    ids=sorted(g.utterance_id,key=lambda u:hashlib.sha256(('20261203'+m+u).encode()).digest())[:3]
    expected.update((m,u) for u in ids)
selection=[r for r in dev if (r['meeting_id'],r['utterance_id']) in expected]
if len(selection)==len(expected):
    candidates=[]
    for w in [0,.1,.2,1/3,.5]:
        for t in [.5,.65,.8,.9,1.]:
            values=[run_case(r,w,t) for r in selection]
            right=sum(v[0]==r['truth'] for v,r in zip(values,selection));calls=sum(v[1] for v in values)
            candidates.append((right-.005*calls,-calls,-w,-t))
    value,neg_calls,nw,nt=max(candidates)
    policies.append(('SV + selective native Qwen',-nw,-nt))
    dump(dict(development_keys=[(r['meeting_id'],r['utterance_id']) for r in selection],development_n=len(selection),weight=-nw,
              threshold=-nt,penalty_per_call=.005,score='correct minus .005 per LLM call; ties prefer fewer calls and less weight'),
         out(11)/'native_gate_config.json')
preds=[];summary=[]
for name,w,t in policies:
    for r in test:
        pred,call=run_case(r,w,t);baseline,_=run_case(r,0,1)
        preds.append(dict(meeting_id=r['meeting_id'],utterance_id=r['utterance_id'],policy=name,weight=w,trigger=t,
                          truth=r['truth'],base=baseline,prediction=pred,called=call,native_response=r['raw']))
df=pd.DataFrame(preds)
if len(df):
    for name,g in df.groupby('policy',sort=False):
        before=g.base.ne(g.truth);after=g.prediction.ne(g.truth)
        pp,lo,hi=cluster(g,before.astype(int)-after.astype(int),np.ones(len(g)))
        summary.append(dict(policy=name,n=len(g),meetings=g.meeting_id.nunique(),eligible_dev=len(selection),errors=after.sum(),sae=100*after.mean(),
                            recovered=(before&~after).sum(),introduced=(~before&after).sum(),net_pp=pp,low=lo,high=hi,local_calls=g.called.sum(),
                            scope='evaluation with complete local first-step bare-letter probability vector'))
csv(df,out(11)/'native_fusion_predictions.csv');csv(pd.DataFrame(summary),out(11)/'native_fusion_metrics.csv')
