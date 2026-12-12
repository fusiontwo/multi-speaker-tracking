"""Render opposite-bearing features for the first four nonempty T1 training examples."""
import json
from pathlib import Path
import random
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'completion-20261203/gemma'))
import counterfactual as data
import pllm_render as render
sys.path.insert(0,str(HERE.parents[1]/'recipes'))
import phasecoder_trackb_20261130 as tb

out=HERE/'gemma-pairs'
out.mkdir(exist_ok=True)
if (out/'roster.json').exists():sys.exit(0)
scenes={s['id']:s for s in map(json.loads,(data.SOURCE/'specs-train.jsonl').read_bytes().splitlines())}
examples=[(s['id'],qi) for s in scenes.values() for qi,q in enumerate(s['qa']) if q['task']=='T1']
rng=random.Random(20261202)
cohort=rng.sample(examples,2500)
draws=[]
while len(draws)<16000:draws.extend(rng.sample(cohort,len(cohort)))
draws=draws[:16000]
rng.shuffle(draws)
rows=[]
for ix,(sid,qi) in enumerate(draws):
    ans=data.targets(scenes[sid],scenes[sid]['qa'][qi])
    if ans and sid not in [r['id'] for r in rows]:
        rows.append(dict(id=sid,qi=qi,answers=ans,first_update=ix//8+1))
    if len(rows)==4:break
import jax
assert jax.default_backend()=='cpu'
render.BATCH=16
cu,mh,pm,ut=tb.import_official()
hp=mh.HParams()
model=cu.load_model(checkpoint_path=tb.CKPT,hparams=hp)
for row in rows:
    sid=row['id']
    sc=scenes[sid]
    _,wave=render.render(json.dumps(sc))
    windows=np.concatenate([render.windows(wave),np.zeros((1,data.C.WIN,8),np.float32)])
    feats=[]
    for part in range(0,len(windows),16):
        w=windows[part:part+16]
        w=np.pad(w,((0,16-len(w)),(0,0),(0,0)))
        feats.append(ut.get_mag_phase_features(jax.numpy.asarray(w),hparams=hp))
    arrays={}
    for key,axes in [('native',[1,1,1]),('rotated',[-1,-1,1])]:
        xyz=np.array(sc['mics_rel'])*axes
        mpe=pm.arbitrary_mic_geometry_embeddings(xyz,embedding_dim=hp.transformer_embed_dim)
        emb=np.concatenate([np.asarray(cu.eval_step(model,x,mpe)[3],dtype=np.float16) for x in feats])[:len(windows)]
        padded=np.repeat(emb[-1:],data.C.N_SPATIAL,axis=0)
        padded[:len(windows)-1]=emb[:-1]
        arrays[key]=padded
    np.savez(out/(sid+'.npz'),**arrays)
data.seal(out/'roster.json',rows)
