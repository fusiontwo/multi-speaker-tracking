"""Compare each first native chunk and prepare a measured first-boundary numerical replay."""
import json
import os
from pathlib import Path
import sys
import numpy as np

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'completion-20261203/nemotron'))
import first_chunk as trace
out=d/'nemo'
read=trace.study.load
rows={s:read(out/s/'trace.json') for s in ('A','B')}
a,b=rows.values()
result=trace.compare(a,b)
result['initial_equal']=a['initial']==b['initial']
result['initial_by_input']={k:a['initial'][k]==b['initial'][k] for k in a['initial']}
result['runtime']={s:r['runtime'] for s,r in rows.items()}
result['module_groups']={}
for family,terms in [('GELU',('gelu',)),('normalization',('norm',)),('attention',('attention',)),('encoder_layer',('conformerlayer',)),('residual_named',('residual',))]:
    pairs=[(x,y) for x,y in zip(a['calls'],b['calls']) if any(t in x['type'].lower() for t in terms)]
    diffs=[dict(name=x['name'],type=x['type'],entry=x['entry'],inputs_equal=x['inputs']==y['inputs'])
           for x,y in pairs if x['output']!=y['output']]
    result['module_groups'][family]=dict(observed=len(pairs),different=len(diffs),first=diffs[0] if diffs else None)
first=result['first_observed_module_boundary']
if first and result['archive_matched']=={'A':16,'B':16}:
    calls=[r['calls'][first['call']] for r in rows.values()]
    targets={s:dict(call=first['call'],entry=first['entry'],name=first['name'],leaves={}) for s in rows}
    size=0
    for group in ('inputs','output'):
        pairs=list(trace.tensor_pairs(calls[0][group],calls[1][group]))
        if not pairs:continue
        path,left,right=next((p for p in pairs if p[1]!=p[2]),pairs[0])
        for s,binding in zip(rows,(left,right)):
            targets[s]['leaves'][group]=dict(path=list(path),bound=binding)
            size+=8*int(np.prod(binding['shape']))
    stat=os.statvfs(out)
    if size and stat.f_bavail*stat.f_frsize>=43_500_000_000+size+5_000_000:
        for s,t in targets.items():trace.study.dump(out/s/'numeric-target.json',t)
        if all((out/s/'numeric/trace.json').exists() for s in rows):
            op={s:read(out/s/'numeric/trace.json') for s in rows}
            assert all(op[s]['target']==targets[s] for s in rows)
            result['first_operation']={s:v['operation'] for s,v in op.items()}
            result['native_difference']={}
            values={}
            for group in targets['A']['leaves']:
                left,right=[np.load(out/s/'numeric'/(group+'.npy'),mmap_mode='r') for s in rows]
                diff=np.abs(left-right)
                result['native_difference'][group]=dict(total=int(diff.size),changed=int(np.count_nonzero(diff)),
                    maximum=float(diff.max()),mean=float(diff.mean()))
                values[group]=(left,right)
            exact=all(v['operation'].get('module')=='torch.nn.modules.activation.GELU' and v['operation'].get('approximate')=='none' for v in op.values())
            if exact and first['inputs_equal'] and 'inputs' in values and all(x['bound']['dtype']=='torch.bfloat16' for t in targets.values() for x in t['leaves'].values()):
                result['actual_chunk_gelu_triples']=trace.gelu_triples(values['inputs'][0],*values['output'],read(trace.HERE/'archived-gelu.json')['changed'])
        else:
            trace.study.dump(out/'first-boundary.json',result)
            sys.exit(0)
trace.study.dump(out/'comparison.json',result)
