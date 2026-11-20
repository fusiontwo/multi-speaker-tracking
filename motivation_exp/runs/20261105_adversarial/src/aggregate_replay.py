import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parents[1]/'src'))
from motivation.metrics import errors
from run_baselines import score
scenes=json.loads((R/'data/replay_three_v2_scenes.json').read_text());raw=[];orows=[]
for s in scenes:
 active={u['device'] for u in s['segments']}
 for variant in ['legacy16','strong16','strong4','legacy16norm','strong16norm','strong4norm','measured_bank','measured_bank_normalized']:
  p=R/f'results/{variant}/{s["id"]}.json' if variant.startswith('measured') else R/f'results/replay_baselines/{s["id"]}_{variant}.json'
  b=json.loads(p.read_text());cp=b['cpwer'];row=dict(scene=s['id'],concurrent=s['concurrent'],rotation=s['rotation'],variant=variant,utterances=len(b['rows']),success=sum(u['success'] for u in b['rows']),empty=sum(u['empty'] for u in b['rows']),activity_miss=sum(u['coverage']<.5 for u in b['rows']),errors=cp['total_errors'],words=cp['n_words'],cpwer=cp['cpwer'],seconds=b['seconds'],der=b['diar_metrics']['der'],predicted_inventory=len({q['speaker'] for q in b['diar']}))
  if variant.startswith('measured'):
   proposed={q['location'] for q in b['streams'] if q['asr']['text'].strip()};row.update(proposed_locations=len(proposed),true_locations=len(proposed&active),false_locations=len(proposed-active))
  raw.append(row)
  if variant=='measured_bank_normalized':
   streams={q['location']:q for q in b['streams']}
   for u in s['segments']:orows.append(dict(scene=s['id'],concurrent=s['concurrent'],speaker=u['speaker'],device=u['device'],**errors(u['text'],streams[u['device']]['asr']['text']),oracle='GT speaker-to-device matching, location stream selection; not deployable'))
df=pd.DataFrame(raw);df.to_csv(R/'results/replay_baseline_metrics.csv',index=False);pd.DataFrame(orows).to_csv(R/'results/replay_location_oracle.csv',index=False)
summary=[]
for (v,n),g in df.groupby(['variant','concurrent']):summary.append(dict(variant=v,concurrent=int(n),recordings=len(g),reference_utterances=int(g.utterances.sum()),success=int(g.success.sum()),empty=int(g['empty'].sum()),activity_miss=int(g.activity_miss.sum()),cpwer=float(g.errors.sum()/g.words.sum()),seconds=float(g.seconds.sum()),mean_predicted_inventory=float(g.predicted_inventory.mean())))
(R/'results/replay_summary.json').write_text(json.dumps(dict(level='B',recordings=len(scenes),references=sum(len(s['segments']) for s in scenes),distinct_source_identities=3,source_independent=False,physical_angle_mapping_known=False,conditions=summary,oracle_location_success=sum(q['success'] for q in orows),limitations=['Only three short headset snippets with residual leakage; no natural conversational context.','Three device rotations, one room/session; dependent repeats, not independent statistical samples.','Measured filter bank calibrated for these physical positions; source/device/room confounds remain.','v1 failed startup marker, all excluded. v2 warmup and independent end markers passed for every included recording.']),indent=2))
fig,ax=plt.subplots(figsize=(8,4))
for v in ['legacy16norm','strong16norm','strong4norm','measured_bank_normalized']:
 g=df[df.variant==v].groupby('concurrent')[['empty','utterances']].sum();ax.plot(g.index,g['empty']/g.utterances,'o-',label=v)
ax.set(xticks=[1,2,3],xlabel='Concurrent replay sources (not total meeting inventory)',ylabel='Empty matched transcript fraction',title='Level B: verified USB subset, 9 recordings / 18 utterances\n3 source identities, 3 device rotations; angles unknown');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(R/'plots/concurrency_vs_empty.png',dpi=160)
fig,ax=plt.subplots(figsize=(8,4));g=df.groupby('variant')[['errors','words']].sum();ax.bar(range(len(g)),g.errors/g.words);ax.set(xticks=range(len(g)),xticklabels=g.index,ylabel='cpWER including extra streams',title='Level B: 9 recordings / 18 references; static channel/filter comparison');ax.tick_params(axis='x',rotation=60);fig.tight_layout();fig.savefig(R/'plots/replay_spatial_comparison.png',dpi=160)
print(pd.DataFrame(summary).to_string(index=False));print('GT-location oracle success',sum(q['success'] for q in orows),'/',len(orows))
