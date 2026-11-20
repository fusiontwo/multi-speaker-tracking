import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];rng=np.random.default_rng(20261105)
scenes=json.loads((R/'data/scenes.json').read_text());allrows=[];summary={};speakers=[];orows=[]
for variant in ['legacy','strong']:
 bs=[json.loads((R/f'results/baselines/{s["id"]}_{variant}.json').read_text()) for s in scenes]
 rows=[dict(**u,scene=b['scene'],meeting=b['scene'].split('_')[0],variant=variant) for b in bs for u in b['rows']];allrows+=rows
 summary[variant]=dict(n=len(rows),segmentation_miss=sum(u['coverage']<.5 for u in rows),empty=sum(u['empty'] for u in rows),success=sum(u['success'] for u in rows),cpwer=sum(b['cpwer']['total_errors'] for b in bs)/sum(b['cpwer']['n_words'] for b in bs),cpwer_words=sum(b['cpwer']['n_words'] for b in bs),lexical_reference_count=sum(b['lexical_reference_count'] for b in bs),seconds=sum(b['baseline_seconds'] for b in bs),mean_der=float(np.mean([b['diar_metrics']['der'] for b in bs])))
 for b in bs:
  speakers += [dict(scene=b['scene'],variant=variant,**u) for u in b['cpwer']['per_speaker']]
base={u['id']:u for u in allrows if u['variant']=='strong'}
for s in scenes:
 for u in s['segments']:
  o=json.loads((R/f'results/oracles/{u["id"]}.json').read_text());b=base[u['id']];acts=o['actions']
  row=dict(id=u['id'],meeting=s['meeting'],baseline=b['success'],empty=b['empty'],coverage=b['coverage'],duration=u['end']-u['start'],overlap=u['overlap_fraction'])
  for name,choices in [('gt_timing_fixed_ch0',['gt_timing_ch0']),('gt_timing_channel_oracle',[f'gt_timing_ch{k}' for k in range(4)]),('gt_timing_pred_activity_identity_oracle',['gt_timing_pred_activity_gss']),('gt_timing_gt_activity',['gt_timing_gt_activity_gss']),('finite_action_oracle',list(acts))]:
   available=[acts[k]['success'] for k in choices if k in acts]
   row[name]=int(max(available+[b['success']]))
  # Root causes are not identifiable from transcript emptiness alone.
  if b['success']:cause='recognized_at_WER_le_0.2'
  elif b['coverage']<.5:cause='segmentation_activity_miss_observed_other_causes_possible'
  elif b['empty']:cause='empty_with_detected_activity_ambiguous_inventory_attribution_separation_ASR'
  else:cause='nonempty_recognition_or_attribution_error_ambiguous'
  row['failure_evidence_category']=cause;orows.append(row)
odf=pd.DataFrame(orows);summary['oracle_keep_inclusive']={k:int(odf[k].sum()) for k in ['baseline','gt_timing_fixed_ch0','gt_timing_channel_oracle','gt_timing_pred_activity_identity_oracle','gt_timing_gt_activity','finite_action_oracle']}
summary['oracle_note']='Each rung includes KEEP; these are non-nested evidence interventions, not additive causal effects. Finite action oracle includes GT timing and identity, not deployable.'
summary['failure_categories']=odf.failure_evidence_category.value_counts().to_dict()
# Meeting-cluster paired bootstrap: uncertainty is limited by only four meetings.
boot=[]
for _ in range(2000):
 sample=rng.choice(sorted({s['meeting'] for s in scenes}),4,replace=True);vals={}
 for v in ['legacy','strong']:
  rr=[u for m in sample for u in allrows if u['meeting']==m and u['variant']==v];vals[v]=np.mean([u['empty'] for u in rr])
 boot.append(vals['strong']-vals['legacy'])
summary['empty_rate_delta_cluster_bootstrap95']=np.quantile(boot,[.025,.975]).tolist()
(R/'results/baseline_summary.json').write_text(json.dumps(summary,indent=2));pd.DataFrame(allrows).to_csv(R/'results/utterance_diagnostics.csv',index=False);pd.DataFrame(speakers).to_csv(R/'results/speaker_errors.csv',index=False);odf.to_csv(R/'results/oracle_decomposition.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4));xx=np.arange(3)
for j,v in enumerate(['legacy','strong']):ax.bar(xx+(j-.5)*.35,[summary[v][k]/245 for k in ['segmentation_miss','empty','success']],width=.35,label=v)
ax.set(xticks=xx,xticklabels=['Activity coverage <50%','Empty matched text','Utterance WER <=20%'],ylabel='Fraction of reference utterances',title='ICSI: 4 new meetings, 8 x 60 s, 245 complete utterances');ax.legend();fig.tight_layout();fig.savefig(R/'plots/strong_baseline_failure.png',dpi=160)
fig,ax=plt.subplots(figsize=(9,4));df=pd.DataFrame(speakers)
for v in ['legacy','strong']:
 vals=df[df.variant==v].wer.to_numpy();ax.plot(np.arange(len(vals)),np.sort(vals),'o-',label=v)
ax.set(xlabel='Speaker-window, independently sorted per system',ylabel='Permutation-aligned speaker WER',title=f'ICSI lexical UEM: {summary["strong"]["lexical_reference_count"]} utterances; 4 meetings');ax.legend();fig.tight_layout();fig.savefig(R/'plots/per_speaker_error.png',dpi=160)
fig,ax=plt.subplots(figsize=(10,4));oo=summary['oracle_keep_inclusive'];ax.bar(range(len(oo)),oo.values());ax.set(xticks=range(len(oo)),xticklabels=['Baseline','GT time\nch0','GT time\nchannel oracle','GT time +\nmatched pred ID','GT activity\nGSS','Finite action\noracle'],ylabel='Utterances with WER <=20%',title='ICSI, 245 utterances: keep-inclusive ORACLE diagnostics, not deployable');fig.tight_layout();fig.savefig(R/'plots/oracle_decomposition.png',dpi=160)
print(json.dumps(summary,indent=2))
