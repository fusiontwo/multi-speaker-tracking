import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];d=pd.read_csv(R/'results/control_comparison.csv');p=d[(d.extra_budget_fraction==1)&d.budget_valid]
fig,ax=plt.subplots(figsize=(8,4));xx=np.arange(len(p));ax.bar(xx-.18,p.mean_speaker_wer,.36,label='Mean speaker-window WER');ax.bar(xx+.18,p.worst_speaker_wer,.36,label='Worst speaker-window WER');ax.set(xticks=xx,xticklabels=p.policy,ylabel='WER',title='ICSI lexical UEM, 203 references; +100% cap\nDiagnostic average/worst; no fairness policy claim');ax.tick_params(axis='x',rotation=55);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(R/'plots/average_vs_worst.png',dpi=160)
fig,ax=plt.subplots(figsize=(7,4))
for name in ['B1_array_only','B2_AI_only','B3_independent','B3_separate_choice','B4_joint']:
 q=d[(d.policy==name)&d.budget_valid];ax.plot(q.cost_seconds,q.cpwer,'o-',label=name)
ax.set(xlabel='Measured added action + policy seconds',ylabel='cpWER',title='ICSI 203 lexical references / 1,027 words\nSame five action bank; different requested budget caps');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(R/'plots/independent_vs_joint.png',dpi=160)
fig,ax=plt.subplots(figsize=(8,4));ax.bar(range(4),[78,int(78+p[p.policy=='B4_joint'].net.iloc[0]),int(78+p[p.policy=='B5_oracle_marginal'].net.iloc[0]),117]);ax.set(xticks=range(4),xticklabels=['Baseline','Joint deployable\npredicted segments','GT action utility\npredicted segments','GT timing + identity\nfinite action oracle'],ylabel='Utterances with WER <=20%',title='ICSI 245 utterances; information conditions explicitly differ');fig.tight_layout();fig.savefig(R/'plots/oracle_vs_deployable.png',dpi=160)
c=pd.read_csv(R/'results/candidate_ranking.csv');cost=json.loads((R/'results/candidate_inference_cost.json').read_text());q=c[(c.target=='empty_matched_target')&(c.fp_budget_per_minute==1)];base=q[q.method=='acoustic_learned_LOMO'].retrospective_recall_at_fp_budget.iloc[0]
fig,ax=plt.subplots(figsize=(9,4))
for _,row in q.iterrows():
 if row.method not in cost['llm'] or not row.method.endswith('acoustic_context'):continue
 v=cost['llm'][row.method];ax.scatter(v['seconds'],row.retrospective_recall_at_fp_budget-base,label=row.method)
ax.axhline(0,color='gray',ls='--');ax.set(xlabel='Additional local LLM scoring seconds (240 tiles)',ylabel='Recall difference versus acoustic learned predictor',title='ICSI 34 empty-matched target tiles; <=1 false tile/min\nRetrospective threshold analysis; not recovered utterances');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(R/'plots/llm_incremental_vs_cost.png',dpi=160)
