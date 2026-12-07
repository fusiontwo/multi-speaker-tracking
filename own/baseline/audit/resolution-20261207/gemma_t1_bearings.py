"""Build matched 180-degree T1 controls for the complete, existing validation roster."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'completion-20261203/gemma'))
import counterfactual as data
import pllm_render as render


def prepare():
    manifest=data.SOURCE/'specs-val.jsonl'
    dest=data.C.OUT/'gemma-runs/development-t1-bearings'
    dest.mkdir(exist_ok=True,parents=True)
    index=here/'gemma-t1-bearings.json'
    rows={}
    render.BATCH=16
    encoder=None
    encoder_hash=json.loads((data.HERE/'spatial-binding.json').read_bytes())['restored_encoder_state']
    axes=np.array([-1.,-1.,1.])
    for sc in map(json.loads,manifest.read_bytes().splitlines()):
        for qi,q in enumerate(sc['qa']):
            if q['task']!='T1':
                continue
            sid=sc['id']
            present=[s for s in sc['sources'] if not s['dropped']]
            answers=[data.C.answer_t1(present),data.C.answer_t1([dict(s,az=(180+s['az'])%360) for s in present])]
            assert answers[0]==q['answer']
            existing=data.OUT/(sid+'.npz')
            if existing.is_file():
                assert data.digest(existing)==json.loads(existing.with_suffix('.json').read_bytes())['bundle']
                file=existing
            else:
                file=dest/(sid+'.npz')
                if not file.exists():
                    if encoder is None:
                        encoder=render.Encoder()
                        assert encoder.backend=='cpu' and encoder.digest==encoder_hash
                    mics=np.asarray(sc['mics_rel'])
                    for src in present:
                        point=np.asarray(src['pos'])-sc['array_center']
                        np.testing.assert_array_equal(np.linalg.norm(point-mics,axis=1),
                                                      np.linalg.norm(point*axes-mics*axes,axis=1))
                    _,wave=render.render(json.dumps(sc))
                    windows=np.concatenate([render.windows(wave),np.zeros((1,data.C.WIN,8),np.float32)])
                    features={}
                    for label,xyz in [('native',mics),('rotated',mics*axes)]:
                        mpe=encoder.mic_emb(xyz)
                        chunks=[encoder.run(windows[i:i+16],mpe)[0] for i in range(0,len(windows),16)]
                        emb=np.concatenate(chunks).astype(np.float16)
                        padded=np.repeat(emb[-1:],data.C.N_SPATIAL,axis=0)
                        padded[:len(emb)-1]=emb[:-1]
                        features[label]=padded
                    pending=file.with_suffix('.pending')
                    with pending.open('wb') as f:
                        np.savez(f,**features)
                    pending.replace(file)
            with np.load(file) as pair:
                a,b=pair['native'],pair['rotated']
                assert a.shape==b.shape==(188,256) and np.isfinite(a).all() and np.isfinite(b).all()
                rows[sid]=dict(qi=qi,speakers=[s['spk'] for s in present],answers=answers,path=str(file),
                    sha256=data.digest(file),features_differ=not np.array_equal(a,b),reused=file==existing)
    assert len(rows)==32
    data.seal(index,dict(manifest_sha256=data.digest(manifest),encoder=encoder_hash,rows=rows))


if __name__=='__main__':prepare()
