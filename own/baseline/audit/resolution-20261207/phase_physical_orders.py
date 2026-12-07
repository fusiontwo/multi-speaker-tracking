"""Test physically identical microphone orders and native single-coordinate swaps without retraining."""
from itertools import permutations
from pathlib import Path
import hashlib
import json
import sys

import jax
from flax import nnx
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from phase_graft import forward,p


def run():
    scope,template=p.native.setup()
    files=p.R.val_pool_files(96)
    voices=p.R.load_pool(files)
    assert len(files) == len(voices)
    orders=np.asarray(list(permutations(range(4))))
    panels={}
    for key,mics in [
        ("rotation",p.G._gate3d_microphones(None,48,4,geometry_rng=np.random.default_rng(72403),continuous=True)),
        ("arbitrary",p.G._gate3d_microphones(np.random.default_rng(72403),48,4))]:
        dry,dist,mpe,_,az=p.G._gate3d_source_scene(np.random.default_rng(21911),mics,voices,p.R.grids())
        wave=np.concatenate([np.asarray(scope["render"](dry[i:i+8],dist[i:i+8])) for i in range(0,48,8)])
        # Preserve chirality and cyclic speaker order of the training squares. Only the
        # starting index remains unspecified, so average those four cyclic orderings.
        yaw_order=np.argsort(np.arctan2(mics[:,:,1],mics[:,:,0]),axis=1)
        cyclic=np.stack([np.roll(yaw_order,k,axis=1) for k in range(4)],axis=1)
        lookup={tuple(order):i for i,order in enumerate(orders)}
        azimuth_order=np.array([[lookup[tuple(seq)] for seq in layout] for layout in cyclic])
        panels[key]=(wave,mpe,az,azimuth_order)
    source= p.PREV/"phase-transfer/arbitrary_array-endpoint.npz"
    pred=forward(scope["gd"],scope["rest"],scope["hp"],scope["ut"])
    models=[(name,pred,p.R.tree_load(ck,template)[0]) for name,ck in (("healthy",p.PARENT),("collapsed",source))]
    cu,mh,_,ut=p.R.import_official()
    hp=mh.HParams()
    gd,large,rest=nnx.split(cu.load_model(checkpoint_path=p.R.tb.CKPT,hparams=hp),nnx.Param,...)
    models.append(("release_6m",forward(gd,rest,hp,ut),large))
    results={}
    for key,fn,params in models:
        for name,(w,z,az,canonical) in panels.items():
            def probs(wave,mpe):
                return np.concatenate([np.asarray(jax.nn.softmax(fn(params,wave[i:i+8],mpe[i:i+8])[0],axis=1))
                                       for i in range(0,len(wave),8)])
            native=np.stack([probs(w[:,:,order],z[:,order]) for order in orders],axis=1)
            wrong=probs(w,z[:,orders[-1]])
            native_labels=native.argmax(axis=2)
            def hits(v):
                cls=v.argmax(axis=-1)
                angle=p.R.grids()[0][np.minimum(cls,36)]
                return (cls!=37)&(np.abs((angle-az+180)%360-180)<=10)
            def score(v):
                cls=v.argmax(axis=-1)
                forced = p.R.grids()[0][v[:,:37].argmax(axis=-1)]
                return dict(correct10=int(hits(v).sum()),emitted=int((cls!=37).sum()),
                            forced_correct10=int((np.abs((forced-az+180)%360-180)<=10).sum()),
                            histogram=np.bincount(cls,minlength=38).tolist())
            candidates=np.stack([hits(native[:,i]) for i in range(24)],axis=1)
            circle=native[np.arange(len(w))[:,None],canonical].mean(axis=1)
            results[key+"/"+name]=dict(original=score(native[:,0]),coordinate_only_reverse=score(wrong),
                coherent_reverse=score(native[:,-1]),all_orders_mean=score(native.mean(axis=1)),
                sorted_xy_cyclic_mean=score(circle),identical_class_all_orders=int(np.all(native_labels==native_labels[:,:1],axis=1).sum()),
                physical_orders_correct_per_input=candidates.sum(axis=1).tolist(),
                correct_lower_bound=int(candidates.all(axis=1).sum()),correct_upper_bound=int(candidates.any(axis=1).sum()),
                native_classes=native_labels.tolist(),azimuth_degrees=az.tolist())
    result=dict(panels={k:hashlib.sha256(w.tobytes()+z.tobytes()+a.tobytes()).hexdigest()
                        for k,(w,z,a,_) in panels.items()},source_files=[str(f) for f in files],order=orders.tolist(),
                small_sha256={str(ck):hashlib.sha256(ck.read_bytes()).hexdigest() for ck in (p.PARENT,source)},
                evaluated_per_panel=48,results=results)
    (here/"phase-physical-orders.json").write_text(json.dumps(result,separators=(",",":"))+"\n")


if __name__ == "__main__":
    run()
