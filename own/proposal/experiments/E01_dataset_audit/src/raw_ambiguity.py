"""Frozen encoders on text-only causal exclusions, with a durable representation cache."""
import collections,itertools,json,os,sqlite3,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'evaluation/linguistic_proxy'))
import measure
import numpy as np
import torch
from transformers import AutoTokenizer
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
dst=Path(__file__).resolve().parents[1]/'results'/rid
records=json.loads((root/'common/manifests'/rid/'coverage_text_blind.json').read_text())
db=sqlite3.connect(dst/'coverage_text_features.sqlite')
db.execute('create table if not exists scores(model text, meeting text, id text, result text, primary key(model,meeting,id))')
def score(vec,refs,target):
    mat=np.array([[float(vec[target]@vec[(),s]) for s in examples] for k,examples in sorted(refs.items())])
    options=(mat.sum(axis=1,keepdims=True)-mat)/2
    ix=np.array(list(itertools.product(range(3),repeat=len(mat))));v=options[np.arange(len(mat)),ix]
    top=v==v.max(axis=1,keepdims=True);p=(top/top.sum(1,keepdims=True)).mean(0);nn=p[p>0]
    return dict(entropy=float(-np.sum(nn*np.log(nn))/np.log(len(p))),feasible=[s for s,yes in zip(sorted(refs),top.any(0)) if yes],status='ok')
for model in ['minilm','mpnet']:
    done=set(db.execute('select meeting,id from scores where model=?',(model,)).fetchall())
    pending=[r for r in records if (r['meeting_id'],r['utterance_id']) not in done]
    tok=AutoTokenizer.from_pretrained(measure.HERE/'checkpoint'/model,local_files_only=True)
    for start in range(0,len(pending),240):
        batch=pending[start:start+240];entries=[];valid=[]
        for r in batch:
            target=tuple(r['history']),r['text']
            if not 0<len(tok.encode(r['text'],add_special_tokens=False))<=254:
                db.execute('insert into scores values(?,?,?,?)',(model,r['meeting_id'],r['utterance_id'],json.dumps({'status':'target_token_limit'})));continue
            valid.append((r,target));entries.append(target);entries.extend(((),s) for arr in r['profile'].values() for s in arr)
        if entries:
            vec,_=measure.vectors(model,list(dict.fromkeys(entries)),256,'cpu')
            for r,target in valid:
                value=score(vec,r['profile'],target);db.execute('insert into scores values(?,?,?,?)',(model,r['meeting_id'],r['utterance_id'],json.dumps(value)))
        db.commit();print(model,start+len(batch),'of',len(pending),flush=True)
summary=dst/'coverage_text_ready.json';summary.write_text(json.dumps(dict(n=len(records),scores=db.execute('select count(*) from scores').fetchone()[0]))+'\n')
