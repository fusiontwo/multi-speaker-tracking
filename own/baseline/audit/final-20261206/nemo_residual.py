"""Read both operands and both sums at the actual TransformerBlock residual boundaries."""
from pathlib import Path
import ast,json,time
d=Path(__file__).resolve().parent
root=d.parents[1]/'.artifacts/env'
traces={};sources={}
for side,env in [('A','cu13'),('B','cu12')]:
    path=next((root/('nemotron-official-'+env)).glob('lib/python*/site-packages/nemo/collections/asr/modules/transformer_encoder.py'))
    cls=next(c for c in ast.parse(path.read_bytes()).body if getattr(c,'name',None)=='TransformerBlock')
    forward=next(fn for fn in cls.body if getattr(fn,'name',None)=='forward')
    expected=[
        'x = x + self.drop(self.attn(self.norm1(x), block_mask=block_mask, pos_emb=pos_emb, attn_mask=attn_mask))',
        'x = x + self.drop(self.ffn(self.norm2(x)))','return x']
    assert [ast.unparse(v) for v in forward.body]==expected
    sources[side]=dict(path=str(path),line=forward.lineno,body=expected)
    calls=json.loads((d/'nemo'/side/'trace.json').read_bytes())['calls']
    rows={}
    for block in [v for v in calls if v['type']=='TransformerBlock']:
        name=block['name']
        nested=[v for v in calls if block['entry']<v['entry']<v['exit']<block['exit']]
        drops=sorted([v for v in nested if v['name']==name+'.drop'],key=lambda v:v['entry'])
        norm=next(v for v in nested if v['name']==name+'.norm2')
        assert len(drops)==2 and drops[0]['exit']<norm['entry']<norm['exit']<drops[1]['entry']
        x=block['inputs'][0][0];y=norm['inputs'][0][0]
        rows[name]=dict(attention=(x,drops[0]['output'],y),ffn=(y,drops[1]['output'],block['output']))
    traces[side]=rows
assert traces['A'].keys()==traces['B'].keys()
comparison={}
for key,a in traces['A'].items():
    b=traces['B'][key]
    comparison[key]={site:dict(zip(('skip_equal','branch_equal','sum_equal'),[x==y for x,y in zip(a[site],b[site])])) for site in ('attention','ffn')}
totals={site:dict(sums=len(comparison),different=sum(not v[site]['sum_equal'] for v in comparison.values()),
            equal_inputs_different_sum=sum(v[site]['skip_equal'] and v[site]['branch_equal'] and not v[site]['sum_equal'] for v in comparison.values()),
            first=next((k for k,v in comparison.items() if not v[site]['sum_equal']),None)) for site in ('attention','ffn')}
out=d/'nemo/residual-bounds.json'
out.write_text(json.dumps(dict(at=time.time(),sources=sources,guarded_native_chunks=1,per_installation=True,summary=totals,blocks=comparison),indent=1)+'\n')
print(totals)
