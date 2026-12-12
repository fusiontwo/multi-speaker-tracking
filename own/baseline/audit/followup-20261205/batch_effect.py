"""Summarize the measured factorial contrasts after the fourth full arm completes."""
from pathlib import Path
from statistics import mean
import json

here=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_bytes())

latest=read(here/'batch-eight-result.json')
if not latest['complete'] or latest['scenes']!=1000:
    raise SystemExit('The full FP32 batch-eight arm has not completed.')
source=here.parent/'completion-20261203/variable'
previous=read(source/'full-precision.json')['summary']
metric='delta_ITD_gccphat_mean'
f1=previous['fp32']['metrics'][metric]
a1=previous['amp']['metrics'][metric]
a8=previous['amp']['archived_amp'][metric]
f8=latest['ditd']
roster={}
panel=[]
for p in (here/'fp32-b8').glob('*.json'):
    group=read(p)
    table=roster.setdefault(group['subset'],{})
    if set(table).intersection(group['rows']):raise ValueError('Duplicate scene')
    table.update(group['rows'])
    if 'front_end_fp32_b1_vs_b8' in group:
        panel.append(dict(subset=group['subset'],**group['front_end_fp32_b1_vs_b8']))
rows=[r for t in roster.values() for r in t.values()]
assert sorted(map(len,roster.values()))==[500,500] and abs(mean(r['official'] for r in rows)-f8)<1e-8
summary=dict(fp32_b1=f1,fp32_b8=f8,amp_b1=a1,amp_b8=a8,
             batch_effect_fp32=f8-f1,batch_effect_amp=a8-a1,amp_minus_fp32_at_b8=a8-f8,
             amp_minus_fp32_at_b1=a1-f1,interaction=(a8-f8)-(a1-f1),
             scores_independent_mean=mean(r['independent'] for r in rows),
             changed_lags=sum(not r['same_lags'] for r in rows),changed_waves=sum(not r['same_waveform'] for r in rows),
             front_end=panel,subsets={k:mean(r['official'] for r in t.values()) for k,t in roster.items()})
p=here/'batch-eight-comparison.json'
tmp=p.with_suffix('.pending')
tmp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
tmp.replace(p)
