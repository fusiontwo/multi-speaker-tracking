"""Localize the 98,656 to 122,656 change using reciprocal frozen-parameter substitutions."""
import hashlib
import json
import sys
from pathlib import Path

import jax
import numpy as np
from flax import nnx

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"final-20261206"))
import phase as p

def forward(gd,rest,hp,utils):
    @jax.jit
    def predict(params,wave,coords):
        model=nnx.merge(gd,params,rest)
        feats=utils.get_mag_phase_features(wave,hparams=hp)
        az,_,_,latent=p.R.forward_logits(model,feats,coords)
        return az,latent
    return predict

def run():
    scope,template=p.native.setup()
    files=p.R.val_pool_files(64)
    pool=p.R.load_pool(files)
    assert len(pool)==len(files)
    # Reuse dry speech, azimuth and distance draws on a rotated square and an arbitrary array.
    n=128
    panels={}
    for name,mics in [("rotated_square",p.G._gate3d_microphones(None,n,4,geometry_rng=np.random.default_rng(37713),continuous=True)),
                      ("random_3d",p.G._gate3d_microphones(np.random.default_rng(37713),n,4))]:
        dry,dist,z,label,angle=p.G._gate3d_source_scene(np.random.default_rng(57713),mics,pool,p.R.grids())
        wave=np.concatenate([np.asarray(scope["render"](dry[i:i+16],dist[i:i+16])) for i in range(0,n,16)])
        assert np.isfinite(z).all() and np.isfinite(wave).all()
        panels[name]=(wave,z,label,angle)
    assert np.array_equal(panels["rotated_square"][3],panels["random_3d"][3])

    def measure(predict,params):
        results={}
        for name,(wave,z,label,angle) in panels.items():
            outputs=[predict(params,wave[i:i+16],z[i:i+16]) for i in range(0,n,16)]
            logits,hidden=[np.concatenate(chunk) for chunk in zip(*outputs)]
            predicted=logits.argmax(1)
            forced=logits[:,:p.R.NO_AZ].argmax(1)
            err=np.abs((p.R.grids()[0][forced]-angle+180)%360-180)
            hist=np.bincount(predicted,minlength=38)
            results[name]=dict(n=n,emitted=int((predicted!=37).sum()),forced_acc10=float(np.mean(err<=10)*100),
                forced_mae=float(err.mean()),classes=int(np.count_nonzero(hist)),histogram=hist.tolist(),
                mean_latent_sd=float(hidden.std(0).mean()),mean_logit_sd=float(logits.std(0).mean()))
        return results

    parent,collapsed=[p.R.tree_load(f,template)[0] for f in (p.PARENT,p.PREV/"phase-transfer/arbitrary_array-endpoint.npz")]
    pred=forward(scope["gd"],scope["rest"],scope["hp"],scope["ut"])
    out={"parent":measure(pred,parent),"collapsed":measure(pred,collapsed)}
    for keys in [("dense_azimuth",),("dense_1","dense_2","dense_azimuth"),("transformer_block_list",),("proj_layer","cls_tokens")]:
        for tag,base,donor in [("restore",collapsed,parent),("ablate",parent,collapsed)]:
            state=jax.tree_util.tree_map_with_path(lambda path,x,y:y if path[0].key in keys else x,base,donor)
            out[tag+"_"+"+".join(keys)]=measure(pred,state)
    # Localize the reciprocal trunk effect down to a block and an operation group.
    for index in parent["transformer_block_list"]:
        for subsystem in ("all","attention","feedforward","normalization"):
            def selected(path):
                if path[0].key != "transformer_block_list" or path[1].key != index:
                    return False
                name=path[2].key
                return (subsystem=="all" or subsystem=="attention" and name=="attention" or
                        subsystem=="feedforward" and name in ("dense_1","dense_2") or
                        subsystem=="normalization" and name in ("layer_norm_1","layer_norm_2"))
            for tag,base,donor in [("restore",collapsed,parent),("ablate",parent,collapsed)]:
                state=jax.tree_util.tree_map_with_path(lambda path,x,y:y if selected(path) else x,base,donor)
                out[f"{tag}_block{index}_{subsystem}"]=measure(pred,state)
    cu,mh,_,ut=p.R.import_official()
    hp=mh.HParams()
    large=cu.load_model(checkpoint_path=p.R.tb.CKPT,hparams=hp)
    gd,params,rest=nnx.split(large,nnx.Param,...)
    out["public_6m"]=measure(forward(gd,rest,hp,ut),params)
    payload=dict(device=str(jax.devices()[0]),utterances=[str(f) for f in files],
        physical_inputs={k:hashlib.sha256(w.tobytes()+z.tobytes()+l.tobytes()).hexdigest() for k,(w,z,l,_) in panels.items()},
        checkpoints={str(f):hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in
                     (p.PARENT,p.PREV/"phase-transfer/arbitrary_array-endpoint.npz")},results=out)
    (here/"phase-graft.json").write_text(json.dumps(payload,indent=1)+"\n")

if __name__=="__main__":
    run()
