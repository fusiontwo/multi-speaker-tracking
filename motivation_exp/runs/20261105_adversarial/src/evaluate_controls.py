"""Exploratory leave-meeting-out action-value screen. Evaluation labels stay here."""
import sys,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parents[1]/'src'))
from motivation.real import match_words
from motivation.metrics import errors
from run_baselines import score
def main():
 scenes={s['id']:s for s in json.loads((R/'data/scenes.json').read_text())}
 bases={sid:json.loads((R/f'results/baselines/{sid}_strong.json').read_text()) for sid in scenes}
 bank=[json.loads(p.read_text()) for p in sorted((R/'results/action_table').glob('*.json'))]
 assert len(bank)==sum(len(b['segments']) for b in bases.values())
 acts=['raw_energy1_beam1','raw_energy1_beam5','gss_energy2_beam1','gss_energy2_beam5','gss_all4_beam1']
 X=np.array([r['features'] for r in bank]);Y=np.zeros((len(bank),len(acts)));H=Y.copy();G=Y.copy();C=Y.copy();labels=[]
 for i,r in enumerate(bank):
  s=scenes[r['scene']];b=bases[r['scene']];orig={q['id']:q for q in b['rows']}
  unaffected=[w for k,seg in enumerate(b['segments']) if k!=r['segment_index'] for w in seg['asr']['words']]
  for j,a in enumerate(acts):
   rec=r['actions'][a];texts=match_words(s['segments'],unaffected+rec['asr']['words'],b['diar_metrics']['mapping'])
   new={u['id']:errors(u['text'],texts[u['id']]) for u in s['segments']}
   gain=sum(new[k]['success'] and not orig[k]['success'] for k in orig);harm=sum(orig[k]['success'] and not new[k]['success'] for k in orig)
   G[i,j]=gain;H[i,j]=harm;Y[i,j]=gain-2*harm;C[i,j]=rec['cost_seconds']
   labels.append(dict(id=r['id'],action=a,recovered=gain,harmed=harm,utility=Y[i,j],cost=C[i,j]))
 pd.DataFrame(labels).to_csv(R/'results/action_evaluation_labels.csv',index=False)
 meetings=sorted({r['meeting'] for r in bank});P=np.zeros_like(Y);cost_pred=np.zeros_like(C);inftime={};models={}
 for m in meetings:
  train=np.array([r['meeting']!=m for r in bank]);test=~train
  model=make_pipeline(StandardScaler(),Ridge(alpha=10.));model.fit(X[train],Y[train]);t=time.perf_counter();P[test]=model.predict(X[test]);inftime[m]=time.perf_counter()-t
  # Training-only conservative cost estimate. Never inspect test action costs to rank.
  for j in range(len(acts)):
   cost_pred[test,j]=np.quantile(C[train,j]/(1+.1*X[train,0]),.95)*(1+.1*X[test,0])
  models[m]=dict(train_meetings=[q for q in meetings if q!=m],test_meeting=m,alpha=10.,predict_seconds=inftime[m])
 (R/'results/controller_folds.json').write_text(json.dumps(models,indent=2))
 prediction_rows=[dict(id=r['id'],meeting=r['meeting'],action=a,predicted_utility=float(P[i,j]),actual_utility=float(Y[i,j]),recovered=float(G[i,j]),harmed=float(H[i,j])) for i,r in enumerate(bank) for j,a in enumerate(acts)]
 pd.DataFrame(prediction_rows).to_csv(R/'results/utility_predictions.csv',index=False)
 (R/'results/utility_prediction_summary.json').write_text(json.dumps(dict(action_pairs=int(Y.size),beneficial_pairs=int((Y>0).sum()),harmful_pairs=int((H>0).sum()),benefit_auc=float(roc_auc_score((Y>0).ravel(),P.ravel())),harm_auc_using_negative_utility=float(roc_auc_score((H>0).ravel(),-P.ravel())),note='Out-of-fold scalar net utility; not separately calibrated benefit/harm probability or causal effect; correlated actions and four meeting clusters.'),indent=2))
 # Independent controller adds separately estimated spatial effect (beam5)
 # and decoder effect (all4 beam1). Joint controller estimates each pair directly.
 independent=P.copy();independent[:,0]=P[:,1]+P[:,4];independent[:,2]=P[:,3]+P[:,4]
 # Stricter independent decisions: choose each axis separately, then compose.
 # The shared scheduler can rank composed actions but cannot change either axis.
 separate=np.full_like(P,-np.inf)
 for i in range(len(bank)):
  spatial_values=[0.,P[i,1],P[i,3]];sp=int(np.argmax(spatial_values));ai=bool(P[i,4]>0)
  if sp==0 and not ai:separate[i]=0.;continue
  action_index=4 if sp==0 else (0 if ai else 1) if sp==1 else (2 if ai else 3)
  separate[i,action_index]=spatial_values[sp]+(P[i,4] if ai else 0.)
 rng=np.random.default_rng(20261105);random=rng.random(Y.shape)
 policies={'B0_keep':np.zeros_like(P),'B1_array_only':np.where(np.array([False,True,False,True,False])[None,:],P,-np.inf),'B2_AI_only':np.where(np.array([False,False,False,False,True])[None,:],P,-np.inf),'B3_independent':independent,'B4_joint':P,'Random':random,'Confidence':np.repeat((-X[:,1])[:,None],len(acts),axis=1),'B5_oracle_marginal':Y}
 policies['B4_confidence_accept']=P
 policies['B3_separate_choice']=separate
 results=[];traces=[]
 for policy,values in policies.items():
  for budget in [0,.10,.25,.50,1.]:
   chosen={};spent=0.;estimated=0.;overhead=0.;violations=[];foldtraces=[]
   for m in meetings:
    ids=np.array([i for i,r in enumerate(bank) if r['meeting']==m]);base_cost=sum(bases[sid]['baseline_seconds'] for sid,s in scenes.items() if s['meeting']==m);cap=base_cost*budget
    if budget==0 or policy=='B0_keep':continue
    scheduler_start=time.perf_counter()
    oh=sum(bank[i]['feature_seconds'] for i in ids)+inftime[m];overhead+=oh;spent+=oh;estimated+=oh
    # Oracle is a local-value heuristic, NOT an exact global budget upper bound.
    cc=C if policy.startswith('B5') else cost_pred
    v=values[ids];chosen_action=np.argmax(v/np.maximum(cc[ids],1e-6),axis=1);rank=np.argsort(-np.max(v/np.maximum(cc[ids],1e-6),axis=1),kind='stable')
    est=oh;actual=oh
    for k in rank:
     i=ids[k];j=int(chosen_action[k]);utility=values[i,j]
     if utility<=0 or est+cc[i,j]>cap:continue
     est+=float(cc[i,j]);actual+=float(C[i,j]);accepted=True;verify_seconds=0.
     if policy=='B4_confidence_accept':
      tv=time.perf_counter();original=bases[bank[i]['scene']]['segments'][bank[i]['segment_index']]['asr'];candidate=bank[i]['actions'][acts[j]]['asr']
      accepted=candidate['avg_logprob']>=original['avg_logprob'] and candidate['no_speech_prob']<=original['no_speech_prob'];verify_seconds=time.perf_counter()-tv;actual+=verify_seconds;est+=verify_seconds
     if accepted:chosen[int(i)]=j
     foldtraces.append(dict(id=bank[i]['id'],action=acts[j],predicted_utility=float(utility),estimated_cost=float(cc[i,j]),measured_action_cost=float(C[i,j]),accepted=bool(accepted),verification_seconds=verify_seconds))
    scheduler_seconds=time.perf_counter()-scheduler_start;actual+=scheduler_seconds;est+=scheduler_seconds;overhead+=scheduler_seconds
    spent+=actual-oh;estimated+=est-oh
    if actual>cap+1e-9:violations.append(m)
   scored=[];g=h=0
   for sid,s in scenes.items():
    b=bases[sid];replace={bank[i]['segment_index']:bank[i]['actions'][acts[j]]['asr']['words'] for i,j in chosen.items() if bank[i]['scene']==sid}
    words=[w for k,seg in enumerate(b['segments']) for w in replace.get(k,seg['asr']['words'])]
    q=score(s,b['diar'],words);old={u['id']:u for u in b['rows']}
    g+=sum(u['success'] and not old[u['id']]['success'] for u in q['rows']);h+=sum(old[u['id']]['success'] and not u['success'] for u in q['rows']);scored.append(q)
   per=[u['wer'] for q in scored for u in q['cpwer']['per_speaker']];times=[t['measured_action_cost'] for t in foldtraces]
   results.append(dict(policy=policy,extra_budget_fraction=budget,recovered=g,harmed=h,net=g-h,cpwer=sum(q['cpwer']['total_errors'] for q in scored)/sum(q['cpwer']['n_words'] for q in scored),selected=len(chosen),cost_seconds=spent,estimated_seconds=estimated,overhead_seconds=overhead,budget_exceeded_meetings=';'.join(violations),budget_valid=not violations,mean_speaker_wer=float(np.mean(per)),worst_speaker_wer=max(per),p95_action_seconds=float(np.quantile(times,.95)) if times else 0,p99_action_seconds=float(np.quantile(times,.99)) if times else 0,oracle=policy.startswith('B5')))
   traces.append(dict(policy=policy,budget=budget,actions=foldtraces))
 df=pd.DataFrame(results);df.to_csv(R/'results/control_comparison.csv',index=False);(R/'results/control_traces.json').write_text(json.dumps(traces,indent=2))
 fig,ax=plt.subplots(figsize=(9,5))
 for p in policies:
  if p=='B0_keep':continue
  d=df[(df.policy==p)&df.budget_valid];ax.plot(d.extra_budget_fraction*100,d.net,'o-',label=p)
 ax.set(xlabel='Requested additional baseline runtime (%)',ylabel='Net recovered reference utterances (gained - harmed)',title='ICSI, 245 refs / 204 predicted segments; 4-fold meeting cross-fit\nInvalid measured-budget points omitted; trace replay, not live scheduler');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(R/'plots/budget_vs_recovery.png',dpi=160)
 fig,ax=plt.subplots(figsize=(8,4));d=df[(df.extra_budget_fraction==1)&df.budget_valid];xx=np.arange(len(d));ax.bar(xx-.18,d.recovered,.36,label='Recovered');ax.bar(xx+.18,d.harmed,.36,label='Harmed');ax.set(xticks=xx,xticklabels=d.policy,ylabel='Reference utterances',title='ICSI, 245 references; +100% runtime cap; WER <=20% success');ax.tick_params(axis='x',rotation=30);ax.legend();fig.tight_layout();fig.savefig(R/'plots/recovery_vs_damage.png',dpi=160)
 print(df[df.extra_budget_fraction==1].to_string(index=False))
if __name__=='__main__':main()
