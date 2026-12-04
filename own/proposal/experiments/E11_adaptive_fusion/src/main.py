from scipy.special import softmax
from scipy.optimize import minimize_scalar
from study import *
dst=out(11);d=aligned()
reliability=pd.read_csv(out(10)/'failure_probabilities.csv').set_index(KEY)
candidates={(r['meeting_id'],r['utterance_id']):r for r in json.loads((out(10)/'candidate_scores.json').read_text())}
dev=d[d.split.eq('dev_set')];test=d[d.split.eq('eval_set')]
def speaker_scores(r):
    v=candidates[r.meeting_id,r.utterance_id];roster=sorted(v['voice_scores'])
    return roster,np.array([-v['spatial_scores'][k] for k in roster]),np.array([v['voice_scores'][k] for k in roster])
val=list(dev.itertuples())
def objective(logtemp,j):
    losses=[]
    for r in val:
        ss=speaker_scores(r); p=softmax(ss[j]/np.exp(logtemp));losses.append(-np.log(max(1e-12,p[ss[0].index(r.speaker)])))
    return np.mean(losses)
temps=[np.exp(minimize_scalar(lambda t:objective(t,j),bounds=(-6,6),method='bounded').x) for j in (1,2)]
language_accuracy={m:(dev[m].eq(dev.speaker).sum()+1)/(len(dev)+2) for m in ['Qwen','Astra']}
def vectors(r):
    roster,angle,cos=speaker_scores(r)
    v=[softmax(angle/temps[0]),softmax(cos/temps[1])]
    for m in ['Qwen','Astra']:
        acc=language_accuracy[m]; pred=getattr(r,m)
        v.append(np.array([acc if k==pred else (1-acc)/(len(roster)-1) for k in roster]) if pred in roster else np.ones(len(roster))/len(roster))
    return roster,np.array(v)
def scores(r,values):return values[0][np.argmax(values[1])]
vvec=[vectors(r) for r in val]
def accuracy(weight):
    return np.mean([roster[np.argmax(np.array(weight)@vec)]==r.speaker for r,(roster,vec) in zip(val,vvec)])
grid=np.linspace(0,1,21); ws=max(grid,key=lambda w:accuracy([w,1-w,0,0]))
t_grid=[.25,.5,.75,1,1.5,2,3,4]
dt=max(t_grid,key=lambda t:np.mean(np.where(dev.duration<=t,dev.Spatial,dev.Acoustic)==dev.speaker))
lp=max(grid,key=lambda v:accuracy([(1-v)*ws,(1-v)*(1-ws),0,v]))
def decisions(r):
    risk=reliability.loc[r.meeting_id,r.utterance_id];roster,p=vectors(r)
    weight=np.array([1-risk.Spatial,1-risk.Acoustic]);weight=weight/weight.sum()
    def at(x):return roster[np.argmax(x)]
    sv=ws*p[0]+(1-ws)*p[1]
    joint=(1-lp)*sv+lp*p[3]
    min_m=min(['Spatial','Acoustic'],key=lambda m:risk[m])
    result={'Qwen':r.Qwen,'Astra':r.Astra,'Spatial':r.Spatial,'Acoustic':r.Acoustic,'SV uniform':at((p[0]+p[1])/2),'SV fixed':at(sv),'SV + Qwen uniform':at((p[0]+p[1]+p[2])/3),'SV + Astra uniform':at((p[0]+p[1]+p[3])/3),'SV + Astra tuned':at(joint),'Duration selector':r.Spatial if r.duration<=dt else r.Acoustic,'Reliability selector':getattr(r,min_m),'SV adaptive weight':at(weight@p[:2]),'V fallback S':r.Spatial if risk.Acoustic>=fallback else r.Acoustic,'SV selective Astra':at(joint) if max(sv)<trigger else at(sv)}
    return result,max(sv),risk
# Tune fallback and selective thresholds only on the four development meetings.
fallback=1;trigger=0
def choose_fallback(t):
    return np.mean([((r.Spatial if reliability.loc[(r.meeting_id,r.utterance_id),'Acoustic']>=t else r.Acoustic)==r.speaker) for r in val])
fallback=max(sorted(set(np.quantile(reliability.query("split=='dev_set'").Acoustic,np.linspace(0,1,11)))|{1.},reverse=True),key=choose_fallback)
def choose_trigger(t):
    value=[]
    for r,(roster,p) in zip(val,vvec):
        a=ws*p[0]+(1-ws)*p[1];call=max(a)<t
        selected=roster[np.argmax((1-lp)*a+lp*p[3] if call else a)]
        value.append(float(selected==r.speaker)-.005*call)
    return np.mean(value)
trigger=max(np.linspace(0,1,21),key=choose_trigger)
records=[]
for r in test.itertuples():
    res,confidence,risk=decisions(r)
    for policy,pred in res.items():
        s=policy in ['Spatial','SV uniform','SV fixed','SV + Qwen uniform','SV + Astra uniform','SV + Astra tuned','Reliability selector','SV adaptive weight','SV selective Astra']
        v=s or policy in ['Acoustic','V fallback S']
        if policy=='Spatial':v=False
        if policy=='V fallback S':s=risk.Acoustic>=fallback
        if policy=='Duration selector':s=r.duration<=dt;v=not s
        l=policy in ['Qwen','Astra','SV + Qwen uniform','SV + Astra uniform','SV + Astra tuned'] or (policy=='SV selective Astra' and confidence<trigger)
        records.append(dict(meeting_id=r.meeting_id,utterance_id=r.utterance_id,policy=policy,prediction=pred,spatial_called=s,acoustic_called=v,language_called=l))
pred=pd.DataFrame(records);csv(pred,dst/'policy_predictions.csv')
z=pred.merge(test[KEY+['speaker','duration','Acoustic','Spatial','Astra','Qwen']],on=KEY,validate='many_to_one')
tab=[]
for name,g in z.groupby('policy',sort=False):
    ref=g.Acoustic!=g.speaker;err=g.prediction!=g.speaker
    sae,lo,hi=cluster(g,err,np.ones(len(g)));delta,dlo,dhi=cluster(g,ref.astype(int)-err.astype(int),np.ones(len(g)))
    g=g.assign(H=g.prediction,H_ok=g.prediction.ne(''))
    seconds=sum(t.loc[~mapped(t,'H'),'duration'].sum() for _,t in g.groupby('meeting_id'))
    tab.append(dict(policy=name,n=len(g),meetings=g.meeting_id.nunique(),errors=err.sum(),sae=sae,low=lo,high=hi,der=100*seconds/g.duration.sum(),recovered=(ref&~err).sum(),new_errors=(~ref&err).sum(),net=ref.sum()-err.sum(),net_pp=delta,net_low=dlo,net_high=dhi,language_calls=g.language_called.sum(),spatial_calls=g.spatial_called.sum(),acoustic_calls=g.acoustic_called.sum()))
for name,models in [('SV oracle',['Spatial','Acoustic']),('SVA oracle',['Spatial','Acoustic','Astra']),('All oracle',MODELS)]:
    err=test[models].ne(test.speaker,axis=0).all(axis=1);rate,lo,hi=cluster(test,err,np.ones(len(test)))
    tab.append(dict(policy=name,n=len(test),meetings=test.meeting_id.nunique(),errors=err.sum(),sae=rate,low=lo,high=hi))
csv(pd.DataFrame(tab),dst/'policy_metrics.csv')
dump(dict(spatial_temp=temps[0],voice_temp=temps[1],fixed_spatial_weight=ws,language_weight=lp,duration_threshold=dt,fallback_threshold=fallback,selective_confidence_trigger=trigger,dev_meetings=sorted(dev.meeting_id.unique()),eval_meetings=sorted(test.meeting_id.unique()),scope='Offline endpoint known; S/V confidence policies consume all features used in their decision. Language risks used only for retrospective analysis.'),dst/'policy_config.json')
dump(dict(status='PARTIAL',expected_samples=len(test),processed_samples=len(test),failed_samples=0,verification_status='Raw predictions saved per policy; validation-only fitting; meeting-paired deltas vs Acoustic',blocker='',next_action='Add candidate-refinement predictions when new Qwen batch is scored'),dst/'main_status.json')
