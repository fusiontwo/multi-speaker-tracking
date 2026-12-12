"""Compare stored scene tokens with the scene-matched rerender at fixed hop offsets."""
from pathlib import Path
import json
import numpy as np
d=Path(__file__).resolve().parent
data=d.parents[1]/'.artifacts/outputs/phasecoder-llm-20261202/data'
old=data.parent/'gemma-runs/fixed-question'
groups=json.loads((d.parent/'completion-20261203/gemma/counterfactual-roster.json').read_bytes())['groups']
out=[]
for split,folder,entries in [('train',d/'gemma-pairs',json.loads((d/'gemma-pairs/roster.json').read_bytes())),('val',old,groups['val']['T1'])]:
    emb=np.load(data/f'emb-{split}.npy',mmap_mode='r')
    idx=json.loads((data/f'index-{split}.json').read_bytes())
    specs={s['id']:s for s in map(json.loads,(data/f'specs-{split}.jsonl').read_bytes().splitlines())}
    for row in entries:
        sid=row['id']
        m=idx[sid]
        r=specs[sid]; k=m['K']
        q=np.array(emb[m['offset']:m['offset']+k],dtype='f4')
        with np.load(folder/(sid+'.npz')) as z:
            same=z['native'][:k].astype('f4');opp=z['rotated'][:k].astype('f4')
        active=sorted({h for h in range(2,k-2) for src in r['sources'] if not src['dropped'] and h*2560<src['start']+src['n'] and h*2560+4000>src['start']})
        active=np.array(active,dtype=int)
        comparisons={}
        for label,v,shift in [('same',same,0),('opposite',opp,0),*[(f'shift_{i}',same,i) for i in (-2,-1,1,2)]]:
            x,y=q[active],v[active+shift]
            cos=(x*y).sum(1)/np.maximum(1e-12,np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
            comparisons[label]=dict(cosine=float(cos.mean()),mae=float(np.abs(x-y).mean()))
        out.append(dict(split=split,sid=sid,active_windows=len(active),hop_samples=2560,window_samples=4000,comparisons=comparisons))
(d/'gemma-alignment.json').write_text(json.dumps(out,indent=1))
