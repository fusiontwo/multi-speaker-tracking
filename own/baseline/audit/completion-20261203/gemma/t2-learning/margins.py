"""Factor the measured E4B first-token margins into common and rotation-sensitive components."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def extract(pairs):
    rows = []
    for p in pairs:
        outputs = p['outputs']
        physical = {outputs[k]['expected']:outputs[k] for k in ('native_physical','rotated_physical')}
        assert set(physical) == {'yes','no'}
        margin = lambda x: x['yes_logit']-x['no_logit']
        a,b = map(margin,(physical['yes'],physical['no']))
        mag,bias=(a-b)/2,(a+b)/2
        z1,z2 = map(margin,[outputs[k] for k in ('native_zero','rotated_zero')])
        assert z1 == z2
        assert bool(mag>abs(bias)) == bool(p['physical']['reference_ranking'])
        rows.append(dict(id=p['id'],yes_margin=a,no_margin=b,rotation_contrast=mag,
                         common_bias=bias,zero_margin=z1,greedy_pair=p['physical']['first'],
                         ranking_pair=mag>abs(bias)))
    return dict(rows=rows,positive_rotation=sum(r['rotation_contrast']>0 for r in rows),
                common_bias_dominates=sum(abs(r['common_bias'])>=abs(r['rotation_contrast']) for r in rows))


def main():
    parent=HERE/'result.json'
    r=json.loads(parent.read_bytes())
    out={k:extract(v['pairs']) for k,v in r['endpoint'].items()}
    print({k:(v['positive_rotation'],v['common_bias_dominates']) for k,v in out.items()})
    level=HERE/'level/result.json'
    l=json.loads(level.read_bytes())
    files=Path(r['checkpoint']).parent
    ptr=list(files.glob('level*/**/*-physical.json'))
    print('gain-file groups',sorted(set(p.parent.name for p in ptr)))
    gain={p.parent.name for p in ptr if '10' in p.parent.name}
    if len(gain)==1:
        directory=files/gain.pop()
        gs=[]
        for base in out['val']['rows']:
            oid=base['id']
            rows={f'{c}_{arm}':json.loads((directory/f'{oid}-{c}-{arm}.json').read_bytes())
                  for c in ('native','rotated') for arm in ('physical','zero')}
            cond=[rows[f'{c}_physical'] for c in ('native','rotated')]
            ranking=all((v['yes_logit']-v['no_logit'])*(1 if v['expected']=='yes' else -1)>0 for v in cond)
            gs.append(dict(id=oid,outputs=rows,physical=dict(first=all(v['first']==v['expected'] for v in cond),reference_ranking=ranking)))
        out['val_gain']=extract(gs)
    out['sha256']={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in (parent,HERE/'margin-registration.md')}
    dest=HERE/'margins.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    tmp.replace(dest)


if __name__=='__main__':
    main()
