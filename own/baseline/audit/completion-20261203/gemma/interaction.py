"""Decompose archived E4B answer logits using paired physical and zero-spatial observations."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def sign(v):
    return 'positive' if v>0 else 'negative' if v<0 else 'equal'


def interaction(a,b,za,zb):
    return dict(full_contrast=a-b, zero_contrast=za-zb, spatial_interaction=(a-b)-(za-zb),
                own_margin_change_A=a-za,own_margin_change_B=zb-b,
                mean_margin=(a+b)/2,full_two_correct=a>0 and b<0,zero_two_correct=za>0 and zb<0)


def main():
    source=HERE/'first-token.json'
    x=read(source)
    hashes={p.name:digest(p) for p in (source,HERE/'first-token-design.md',HERE/'first_token.py',
            HERE/'g3-verdict.json',HERE/'g3-roster.json',HERE/'kv/g3-training.json',HERE/'interaction-registration.md',Path(__file__))}
    for p,k in [('first-token-design.md','design_sha256'),('first_token.py','code_sha256'),('g3-verdict.json','free_generation_verdict_sha256')]:
        assert hashes[p]==x[k]
    training=read(HERE/'kv/g3-training.json')
    assert training['sha256']==x['adapter_sha256'] and training['done']
    assert interaction(3,1,1,-1)['spatial_interaction']==0
    assert interaction(1,-1,0,0)['spatial_interaction']==2
    assert interaction(-1,1,0,0)['spatial_interaction']==-2
    assert interaction(0,0,0,0)['full_two_correct'] is False
    assert interaction(3,-2,3,-2)['spatial_interaction']==0
    roster=read(HERE/'g3-roster.json')['heldout']
    keys={(t,s,q) for t,pairs in roster.items() for s,q in pairs}
    counts={}
    outputs=[]
    for row in x['cases']:
        task,scene,qa=(row[k] for k in ['task','scene','qa'])
        keys.remove((task,scene,qa))
        arms=row['cases']
        native=[]
        for arm in arms:
            f=HERE/'g3-predictions'/f"{arm['mode']}-{scene}-{qa}.json"
            data=read(f)
            assert data['adapter_sha256']==training['sha256'] and data['generated_token_ids'][0]==arm['greedy_positive_control']
            assert (data['task'],data['id'],data['qa'],data['mode'])==(task,scene,qa,arm['mode'])
            hashes[str(f.relative_to(HERE))]=digest(f)
            native.append(data)
        assert native[0]['mono_sha256']==native[1]['mono_sha256']
        if task=='T4':
            assert native[0]['projected_sha256']==native[1]['projected_sha256'] and native[0]['prompt_sha256']!=native[1]['prompt_sha256']
        else:
            assert native[0]['projected_sha256']!=native[1]['projected_sha256'] and native[0]['prompt_sha256']==native[1]['prompt_sha256']
            assert arms[0]['zero']==arms[1]['zero']
        def margin(arm,key):
            v,w=arm[key]['reference_logits']
            return v-w
        d=interaction(*(margin(arm,key) for key in ('full','zero') for arm in arms))
        assert d['full_two_correct']==row['full_own_preference_on_both'] and d['zero_two_correct']==row['zero_own_preference_on_both']
        assert d['spatial_interaction']==d['own_margin_change_A']+d['own_margin_change_B']
        c=counts.setdefault(task,Counter())
        c[sign(d['spatial_interaction'])]+=1
        c['both_arm_margins_improved']+=d['own_margin_change_A']>0 and d['own_margin_change_B']>0
        c['both_answers_ranked_correctly']+=d['full_two_correct']
        outputs.append(dict(task=task,scene=scene,qa=qa,first_different_token_position=row['index'],**d))
    assert not keys and len(outputs)==8
    out=HERE/'interaction.json'
    tmp=out.with_suffix('.pending')
    tmp.write_text(json.dumps(dict(adapter_sha256=training['sha256'],source_files=hashes,counts=counts,rows=outputs),indent=1)+'\n')
    tmp.replace(out)
    print(counts)


if __name__=='__main__':
    main()
