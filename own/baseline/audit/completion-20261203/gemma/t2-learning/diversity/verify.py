"""Independent per-pair recount from file-backed physical geometry and decoded first-token IDs."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
STORE=ROOT/'.artifacts/outputs/phasecoder-llm-20261202'
RUN=STORE/'gemma-runs/t2-diversity-20261204'


def read(p):return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def recount(split,folder,roster,tokenizer):
    scenes=roster['splits'][split]
    entries=list(folder.glob('*.json'))
    assert len(entries)==len(scenes)*4
    raw={}
    for p in entries:
        j=read(p)
        k=j['id'],j['condition'],j['intervention']
        assert k not in raw and j['split']==split
        raw[k]=j
    counts=Counter()
    joins=[]
    for r in scenes:
        s=r['scene']
        v,=[src for src in s['sources'] if not src['dropped']]
        relative=v['pos'][1]-s['array_center'][1]
        assert relative!=0 and abs(sum(m[1] for m in s['mics_rel']))<1.e-4
        margin={}
        for intervention in ('physical','zero'):
            rows=[]
            for pose,flip in [('native',1),('rotated',-1)]:
                out=raw[s['id'],pose,intervention]
                gold='yes' if relative*flip>0 else 'no'
                assert out['expected']==gold
                text=tokenizer.decode([out['greedy_token_id']]).strip().casefold().strip('.,!?')
                assert text==out['first']
                diff=out['yes_logit']-out['no_logit']
                assert math.isfinite(diff)
                rows.append(text==gold and (diff if gold=='yes' else -diff)>0)
                margin[intervention,gold]=diff
            counts[intervention]+=all(rows)
        assert margin['zero','yes']==margin['zero','no']
        joins.append(dict(scene=s['id'],rotation_effect=(margin['physical','yes']-margin['physical','no'])/2))
    return dict(n=len(scenes),physical=counts['physical'],zero=counts['zero'],directions=joins,
                files={p.name:sha(p) for p in sorted(entries)})


def main():
    roster=read(HERE/'roster.json')
    result=read(HERE/'result.json')
    assert sha(Path(result['checkpoint']))==result['sha256']
    rev=read(HERE.parents[1]/'weights.json')['revision']
    tokenfile=STORE/'model'/('gemma-3n-E4B-it@'+rev)/'tokenizer.json'
    tokenizer=Tokenizer.from_file(str(tokenfile))
    checks={s:recount(s,RUN/('endpoint-'+s),roster,tokenizer) for s in ('train','val','fresh')}
    parent=recount('train',RUN/'parent-train',roster,tokenizer)
    assert parent['physical']==result['initial_train']
    for s in checks:
        assert checks[s]['physical']==result['endpoint'][s]['correct'] and checks[s]['zero']==result['endpoint'][s]['zero_correct']==0
    passed=checks['train']['physical']>=12 and all(checks[s]['physical']>=3 for s in ('val','fresh')) and checks['train']['physical']>parent['physical']
    assert passed==result['task_learning'] and not result['official_G3']
    consumed=Counter()
    for u,schedule in zip(result['updates'],roster['schedule'],strict=True):
        expected=[(roster['splits']['train'][n]['scene']['id'],pose) for n,poses in schedule for pose in poses]
        assert list(map(tuple,u['presentations']))==expected and len(set(expected))==8
        consumed.update(expected)
    assert len(consumed)==32 and set(consumed.values())=={2}
    q=dict(pairs=checks,initial=parent,task_learning=passed,checkpoint=result['sha256'],tokenizer=sha(tokenfile),
           result=sha(HERE/'result.json'),roster=sha(HERE/'roster.json'),paid_presentations=sum(consumed.values()),official_cells=0)
    tmp=HERE/'independent.pending'
    tmp.write_text(json.dumps(q,indent=1)+'\n')
    tmp.replace(HERE/'independent.json')


if __name__=='__main__':main()
