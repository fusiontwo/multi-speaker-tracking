"""Verify the complete six-condition panel against raw payloads and test all five predeclared contrasts."""
from itertools import product
from scipy.special import softmax
from scipy.stats import binomtest
import hashlib,json
from study import KEY,aligned,bounds,cluster,csv,draws,dump,np,out,pd,ratio

dst=out(3);sources=list((dst/'astra_context').glob('*.json'))
if len(sources)!=282:raise SystemExit(0)
labels={'ctx0':0,'ctx3':3,'base10':10,'ctx20':20,'ctx30':30,'full':None}
blind={(r['meeting_id'],r['utterance_id']):r for r in json.loads((dst/'blind_requests.json').read_text())}
records=[]
for p in sources:
    r=json.loads(p.read_text());key=(r['meeting_id'],r['utterance_id']);pack=blind[key];n=labels[r['condition']]
    history=pack['history'] if n is None else pack['history'][-n:] if n else []
    payload=json.dumps(dict(enrollment=pack['profile'],previous_utterances=history,current_utterance=pack['text']),ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()==r['content_sha256']
    records.append(dict(meeting_id=key[0],utterance_id=key[1],condition=r['condition'],prediction=r['predicted_speaker'],
                        valid=r['inference_status']=='ok',model=r['model'],effort=r['effort'],prior_turns=len(history),
                        service_input_tokens=r['token_usage']['inputTokens'],elapsed=r['inference_time']))
g=pd.DataFrame(records)
assert not g.duplicated(KEY+['condition']).any() and g.groupby(KEY).size().eq(6).all() and g.meeting_id.nunique()==47
assert set(g.model)=={'gpt-6.2-astra'} and set(g.effort)=={'max'}
truth=aligned()
g=g.merge(truth[KEY+['speaker','split','Spatial','Acoustic','Astra']],on=KEY,validate='many_to_one')
g['wrong']=g.prediction.ne(g.speaker)|~g.valid
members=pd.read_csv(out(1)/'scoring_cluster_membership.csv').query("population=='B'")
test=g[g.split.eq('eval_set')].merge(members[['meeting_id','room','roster','alias_component']],on='meeting_id',validate='many_to_one')
test['meeting']=test.meeting_id
base=test[test.condition.eq('base10')].set_index(KEY)
rows=[]
for condition in [k for k in labels if k!='base10']:
    v=test[test.condition.eq(condition)].set_index(KEY).reindex(base.index)
    delta=base.wrong.astype(int)-v.wrong.astype(int)
    for unit in ['meeting','room','roster','alias_component']:
        groups=v.assign(changes=delta).groupby(unit).changes.agg(['sum','size'])
        values=groups['sum'];k=len(groups)
        if k>=3:
            dist=ratio(values,groups['size'],draws(groups.index));lo,hi=bounds(dist)
            if unit=='meeting':
                discordant=delta[delta!=0];p=binomtest(int(discordant.gt(0).sum()),len(discordant)).pvalue if len(discordant) else 1.
            else:
                null=np.array(list(product([-1,1],repeat=k)))@values
                p=np.mean(abs(null)>=abs(values.sum()))
        else:lo=hi=p=np.nan
        rows.append(dict(condition=condition,unit=unit,n=len(v),groups=k,errors=int(v.wrong.sum()),baseline_errors=int(base.wrong.sum()),
                         recovered=int((delta>0).sum()),introduced=int((delta<0).sum()),gain=100*delta.mean(),low=lo,high=hi,p=p,
                         median_prior_turns=v.prior_turns.median(),median_input_tokens=v.service_input_tokens.median(),median_wall_s=v.elapsed.median()))
stats=pd.DataFrame(rows)
for unit,b in stats.dropna(subset=['p']).groupby('unit'):
    ordered=b.sort_values('p');stats.loc[ordered.index,'holm_five']=np.maximum.accumulate(ordered.p*np.arange(5,0,-1)).clip(0,1)
csv(stats,dst/'astra_official_contrasts.csv')
# Apply the existing dev-frozen hard-label language policy to the same 34 targets.
cfg=json.loads((out(11)/'policy_config.json').read_text());dev=truth[truth.split.eq('dev_set')]
acc=(dev.Astra.eq(dev.speaker).sum()+1)/(len(dev)+2)
candidates={(r['meeting_id'],r['utterance_id']):r for r in json.loads((out(10)/'candidate_scores.json').read_text())}
frozen=pd.read_csv(out(11)/'policy_predictions.csv').pivot(index=KEY,columns='policy',values='prediction')
fusions=[]
for r in test.itertuples():
    key=(r.meeting_id,r.utterance_id);c=candidates[key];speakers=sorted(c['voice_scores'])
    sv=softmax(np.array([c['voice_scores'][s] for s in speakers])/cfg['voice_temp'])+softmax(-np.array([c['spatial_scores'][s] for s in speakers])/cfg['spatial_temp'])
    def fused(pred):
        l=np.array([acc if s==pred else (1-acc)/(len(speakers)-1) for s in speakers]) if pred in speakers else np.ones(len(speakers))/len(speakers)
        return speakers[(sv+l).argmax()]
    b=speakers[sv.argmax()]
    assert b==frozen.loc[key,'SV uniform'] and fused(r.Astra)==frozen.loc[key,'SV + Astra uniform']
    fusions.append(dict(meeting_id=r.meeting_id,utterance_id=r.utterance_id,condition=r.condition,truth=r.speaker,
                        baseline=b,policy=fused(r.prediction),language=r.prediction,sv_both_wrong=r.Spatial!=r.speaker and r.Acoustic!=r.speaker,
                        language_only_correct=not r.wrong and r.Spatial!=r.speaker and r.Acoustic!=r.speaker))
f=pd.DataFrame(fusions);csv(f,dst/'astra_context_fusion_predictions.csv')
res=[]
for c,t in f.groupby('condition'):
    a=t.baseline.ne(t.truth);b=t.policy.ne(t.truth);gain,lo,hi=cluster(t,a.astype(int)-b.astype(int),np.ones(len(t)))
    res.append(dict(condition=c,n=len(t),sv_errors=a.sum(),fused_errors=b.sum(),recovered=(a&~b).sum(),introduced=(~a&b).sum(),
                    gain=gain,low=lo,high=hi,sv_both_wrong=t.sv_both_wrong.sum(),language_rescue=t.language_only_correct.sum()))
csv(pd.DataFrame(res),dst/'astra_context_fusion.csv')
dump(dict(committed=len(g),valid=int(g.valid.sum()),meetings=g.meeting_id.nunique(),official_targets=len(base),model=g.model.iloc[0],
          effort=g.effort.iloc[0],original_prompt_id_disagreements=int((base.prediction!=base.Astra).sum()),all_inputs_verified=True,
          scope='Six contexts per hash-selected target, one per meeting. Five alternatives to fresh 10 turns; two-sided exact paired sign tests with Holm within unit; latencies are service wall time in seconds.'),
     dst/'astra_panel_complete.json')
