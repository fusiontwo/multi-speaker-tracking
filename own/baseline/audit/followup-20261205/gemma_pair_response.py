"""Decompose each measured paired answer preference into prior preference and spatial response."""
import json
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
source=here.parent/'completion-20261203/gemma'
train=here/'gemma-train-pairs'
read=lambda p:json.loads(p.read_bytes())
roster=read(source/'counterfactual-roster.json')['groups']
ck_dir=Path(read(source/'counterfactual-result.json')['resume']).parent
rows={}
for split in ('train','val','test'):
    rows[split]={}
    for task in roster[split]:
        ids=read(train/'selection.json')['ids'][task] if split=='train' else [r['id'] for r in roster[split][task]]
        cases=[]
        for sid in ids:
            if split=='train':
                v=read(train/(sid+'.json'))
                ce=v['ce']; a,b=(r[1]-r[0] for r in ce)
                other=dict(raw_spatial_l2=v['spatial_delta_l2'],projected_l2=v['projected_delta_l2'])
            else:
                v=read(ck_dir/(sid+'-eval.json'))
                a,b=(r[0]-r[1] for r in v['mean_token_logp'])
                other=dict(outputs_identical=v['outputs'][0]['tokens']==v['outputs'][1]['tokens'],
                           generation=v['generation'],ended=v['complete_generations'])
            bias=(a+b)/2;response=(a-b)/2
            hit=a>0 and b<0
            assert hit==(response>abs(bias))
            cases.append(dict(id=sid,bias=bias,rotation_response=response,both_correct=hit,**other))
        rows[split][task]=dict(cases=cases,correct=sum(c['both_correct'] for c in cases),
            expected_direction_of_change=sum(c['rotation_response']>0 for c in cases),
            bias_magnitude_dominates=sum(abs(c['bias'])>=abs(c['rotation_response']) for c in cases),
            mean_abs_bias=mean(abs(c['bias']) for c in cases),mean_abs_response=mean(abs(c['rotation_response']) for c in cases))
p=here/'gemma-pair-response.json'
tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(p)
for split,tasks in rows.items():
    print(split,{name:sum(r[name] for r in tasks.values()) for name in ('correct','expected_direction_of_change','bias_magnitude_dominates')},mean(r['mean_abs_bias'] for r in tasks.values()),mean(r['mean_abs_response'] for r in tasks.values()))
