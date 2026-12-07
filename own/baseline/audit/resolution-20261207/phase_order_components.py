"""Factor a physical channel reversal into its two slot-dependent embeddings at fixed weights."""
from pathlib import Path
import hashlib
import json
import sys
from functools import partial

import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from phase_graft import forward, p


def evaluator(scope):
    @partial(jax.jit, static_argnames=("restore_geometry","restore_absolute"))
    def predict(params, wave, geometry, restore_geometry, restore_absolute):
        model = nnx.merge(scope["gd"],params,scope["rest"])
        feats = scope["ut"].get_mag_phase_features(wave[:,:,::-1],hparams=scope["hp"])
        b, frames, _, both = feats.shape
        mics = both//2
        mags, phases = jnp.split(feats,2,axis=3)
        x = jnp.concatenate((mags,phases),axis=2).transpose(0,1,3,2).reshape(b,frames*mics,-1)
        x = model.proj_layer(x)
        # 'repeat' is the released patch lookup. Reverse its expanded tokens to
        # transport original geometry features with their original audio patches.
        def reverse_patches(v):
            return v.reshape(v.shape[0],frames,mics,-1)[:,:,::-1].reshape(v.shape)
        expanded = (reverse_patches(jnp.repeat(geometry,frames,axis=1)) if restore_geometry
                    else jnp.repeat(geometry[:,::-1],frames,axis=1))
        cls = jnp.broadcast_to(model.cls_tokens.value,(b,model.num_cls_tokens,model.embedding_dim))
        x = jnp.concatenate((cls,x),axis=1)
        x = x.at[:,model.num_cls_tokens:].add(expanded)
        x = model.sin_embedding_layer_frames(x,mics,x.shape[1])
        position = model.sin_embeddings.pe.value[:,:x.shape[1]]
        if restore_absolute:
            cls_n = model.num_cls_tokens
            position = jnp.concatenate((position[:,:cls_n],reverse_patches(position[:,cls_n:])),axis=1)
        x = x+position
        for block in model.transformer_block_list:
            x = block(x)
        x = nnx.relu(model.dense_1(x[:,0]))
        return model.dense_azimuth(nnx.relu(model.dense_2(x)))
    return predict


def main():
    scope,template = p.native.setup()
    assert p.R.MIC_LAYOUT == "repeat"
    params,_ = p.R.tree_load(p.PARENT,template)
    native = forward(scope["gd"],scope["rest"],scope["hp"],scope["ut"])
    probe = evaluator(scope)
    voices = p.R.load_pool(p.R.val_pool_files(96))
    results = {}
    for seed_scene,seed_array in ((21911,72403),(31911,82403)):
        for rotated in (True,False):
            rng = np.random.default_rng(seed_array)
            mics = (p.G._gate3d_microphones(None,48,4,geometry_rng=rng,continuous=True) if rotated
                    else p.G._gate3d_microphones(rng,48,4))
            dry,dist,z,_,az = p.G._gate3d_source_scene(np.random.default_rng(seed_scene),mics,voices,p.R.grids())
            waves = np.concatenate([scope["render"](dry[i:i+8],dist[i:i+8]) for i in range(0,48,8)])
            def batch(fn):
                return np.concatenate([np.asarray(fn(waves[i:i+8],z[i:i+8])) for i in range(0,48,8)])
            ref = batch(lambda w,g:native(params,w,g)[0])
            rev = batch(lambda w,g:native(params,w[:,:,::-1],g[:,::-1])[0])
            ab = {"original":ref,"reversed":rev}
            for a,b,k in ((False,False,"neither"),(True,False,"geometry"),(False,True,"absolute"),(True,True,"both")):
                ab[k] = batch(lambda w,g:probe(params,w,g,a,b))
            assert np.array_equal(ab["neither"].argmax(1),rev.argmax(1))
            assert np.array_equal(ab["both"].argmax(1),ref.argmax(1))
            def value(x):
                labels = x.argmax(1)
                degrees = p.R.grids()[0][np.minimum(labels,36)]
                return dict(success=int(((labels!=37)&(np.abs((degrees-az+180)%360-180)<=10)).sum()),
                            original_class_matches=int((labels==ref.argmax(1)).sum()),
                            max_logit_error_original=float(abs(x-ref).max()),
                            max_logit_error_reversed=float(abs(x-rev).max()),classes=labels.tolist())
            name = "rotated" if rotated else "arbitrary"
            results[f"{seed_scene}/{name}"] = dict(n=len(az),inputs_sha256=hashlib.sha256(waves.tobytes()+z.tobytes()+az.tobytes()).hexdigest(),
                arms={k:value(v) for k,v in ab.items()})
    dest = here/"phase-order-components.json"
    dest.write_text(json.dumps(dict(model_sha256=hashlib.sha256(p.PARENT.read_bytes()).hexdigest(),results=results),indent=1)+"\n")


if __name__ == "__main__":
    main()
