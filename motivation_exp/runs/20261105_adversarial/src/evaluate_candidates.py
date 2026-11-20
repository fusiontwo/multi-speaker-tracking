"""Tile-level diagnostic ranking, separate from acoustic-event and speaker discovery."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
rows=json.loads((R/'data/candidate_inputs.json').read_text());labels=json.loads((R/'data/candidate_evaluation_labels.json').read_text());assert [q['id'] for q in rows]==[q['id'] for q in labels]
X=np.array([q['features'] for q in rows]);meetings=np.array([q['meeting'] for q in rows]);minutes=sum(q['end']-q['start'] for q in rows)/60
sc={'acoustic_residual':np.array([q['acoustic_score'] for q in rows]),'vad_union':X[:,1],'channel_disagreement':X[:,3],'simple_fusion':X[:,2]+X[:,3]};cost={};llmdirs=[d for d in (R/'results').glob('llm*') if (d/'metadata.json').exists()]
for d in llmdirs:
 data=[json.loads((d/f'{q["id"]}.json').read_text()) for q in rows]
 for variant in data[0]['results']:
  name=d.name+'_'+variant;sc[name]=np.array([q['results'][variant]['score'] for q in data]);cost[name]=dict(seconds=sum(q['results'][variant]['seconds'] for q in data),input_tokens=sum(q['results'][variant]['input_tokens'] for q in data),output_tokens=0)
results=[];curves={};operating=[];learned_cost={}
for target in ['empty_matched_target','timing_miss_target']:
 y=np.array([q[target] for q in labels]);scores=dict(sc);pred=np.zeros(len(y));seconds=0.
 for m in sorted(set(meetings)):
  tr=meetings!=m;te=~tr
  if len(set(y[tr]))<2:pred[te]=float(y[tr].mean());continue
  model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=1000,random_state=20261105));model.fit(X[tr],y[tr]);t=time.perf_counter();pred[te]=model.predict_proba(X[te])[:,1];seconds+=time.perf_counter()-t
 scores['acoustic_learned_LOMO']=pred;learned_cost[target]=seconds
 for name,z in scores.items():
  fpr,tpr,ths=roc_curve(y,z,drop_intermediate=False);fpmin=fpr*sum(1-y)/minutes
  curves[target+'|'+name]=dict(fp_per_min=fpmin.tolist(),recall=tpr.tolist())
  for cap in [.5,1.,2.,4.]:
   valid=fpmin<=cap+1e-12;recall=float(max(tpr[valid]));results.append(dict(target=target,method=name,positive_tiles=int(sum(y)),tiles=len(y),minutes=minutes,fp_budget_per_minute=cap,retrospective_recall_at_fp_budget=recall,auc=float(roc_auc_score(y,z))))
  # Train-meeting score calibration only; learned model needs nested predictions
  # for a rigorous threshold, so omit that deployment claim for the learned score.
  if name=='acoustic_learned_LOMO':continue
  for cap in [1.,2.]:
   chosen=np.zeros(len(y),bool)
   for m in sorted(set(meetings)):
    tr=meetings!=m;te=~tr;thresholds=np.r_[np.inf,np.unique(z[tr])[::-1]];trainminutes=sum(rows[i]['end']-rows[i]['start'] for i in np.where(tr)[0])/60
    valid=[v for v in thresholds if ((z[tr]>=v)&(y[tr]==0)).sum()/trainminutes<=cap];th=min(valid);chosen[te]=z[te]>=th
   operating.append(dict(target=target,method=name,calibration_fp_budget=cap,heldout_fp_per_minute=float((chosen&(y==0)).sum()/minutes),heldout_recall=float((chosen&(y==1)).sum()/max(sum(y),1))))
pd.DataFrame(results).to_csv(R/'results/candidate_ranking.csv',index=False);pd.DataFrame(operating).to_csv(R/'results/candidate_calibrated_thresholds.csv',index=False)
(R/'results/candidate_curves.json').write_text(json.dumps(curves,indent=2));(R/'results/candidate_inference_cost.json').write_text(json.dumps(dict(llm=cost,learned_predict_seconds=learned_cost,acoustic_vad_seconds=sum(sum(json.loads(p.read_text())['channel_seconds']) for p in (R/'results/candidates').glob('*.json')),note='LLM costs exclude one-time model loading; acoustic+LLM must also pay acoustic feature costs. No recovery actions or verifier included because ranking only.'),indent=2))
fig,ax=plt.subplots(figsize=(9,5))
for name in list(sc)+['acoustic_learned_LOMO']:
 if any(s in name for s in ['shuffled','wrong','hallucinated']):continue
 c=curves['empty_matched_target|'+name];ax.step(c['fp_per_min'],c['recall'],where='post',label=name)
ax.set(xlim=(0,5),ylim=(0,1),xlabel='False positive 2-second tiles / minute',ylabel='Recall of empty-matched-reference tiles',title=f'ICSI, 240 tiles / 8 minutes; 34 positive tiles\nRetrospective operating curves; NOT new-speaker discovery');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(R/'plots/candidate_false_discovery_recall.png',dpi=160)
df=pd.DataFrame(results);d=df[(df.target=='empty_matched_target')&(df.fp_budget_per_minute==1)]
fig,ax=plt.subplots(figsize=(11,5));ax.bar(range(len(d)),d.retrospective_recall_at_fp_budget);ax.set(xticks=range(len(d)),xticklabels=d.method,ylabel='Recall at <=1 false tile/min',title='ICSI 34 empty-text target tiles / 240; same retrospective false-alarm cap');ax.tick_params(axis='x',rotation=70);fig.tight_layout();fig.savefig(R/'plots/candidate_recall_comparison.png',dpi=160)
print(d[['method','retrospective_recall_at_fp_budget','auc']].to_string(index=False))
