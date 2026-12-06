"""Trace official PhaseCoder operations on fixed-acoustics direction contrasts."""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1]
sys.path.insert(0, str(AUDIT / "phasecoder-geometry-followup"))
import continuous_axes as src

R = src.R
ANGLES = np.arange(-170, 180, 45)
D = len(ANGLES)


def trace(model, feats, geometry):
    mag, phase = jnp.split(feats, 2, axis=3)
    b, f, _, c = mag.shape
    d = dict(magnitude=mag, phase=phase, geometry=geometry)
    patches = jnp.concatenate([mag, phase], axis=2).transpose(0, 1, 3, 2).reshape(b, f*c, -1)
    projection = d["projected"] = model.proj_layer(patches)
    cls = jnp.broadcast_to(model.cls_tokens.value, (b, model.num_cls_tokens, model.embedding_dim))
    x = jnp.concatenate([cls, projection+jnp.repeat(geometry, f, axis=1)], axis=1)
    x = d["combined"] = model.sin_embeddings(model.sin_embedding_layer_frames(x, c, x.shape[1]))
    for i, block in enumerate(model.transformer_block_list):
        x = d[f"block{i}"] = block(x)
        d[f"cls{i}"] = x[:, 0]
    d["dense1"] = model.dense_1(x[:, 0])
    d["relu1"] = nnx.relu(d["dense1"])
    d["dense2"] = model.dense_2(d["relu1"])
    d["representation"] = nnx.relu(d["dense2"])
    d["logits"] = model.dense_azimuth(d["representation"])
    d["posterior"] = jax.nn.softmax(d["logits"])
    d["angle"] = (-180 + 10*jnp.argmax(d["logits"][:, :37], axis=1))[:, None]
    return d


def measures(v):
    x = v.astype(np.float64).reshape(len(v), -1)
    centered = x-x.mean(0)
    gram = centered @ centered.T
    eig = np.maximum(np.linalg.eigvalsh(gram), 0)
    normalized = eig[eig > eig.max()*1e-12]
    if len(normalized):
        p = normalized/normalized.sum()
        erank = float(np.exp(-p @ np.log(p)))
    else:
        erank = 0.
    dist = [pdist(g)/np.sqrt(x.shape[1]) for g in x.reshape(-1, D, x.shape[1])]
    return dict(rms=float(np.sqrt(np.mean(x*x))), variance=float(np.mean(centered**2)),
                mean_direction_pair_rms=float(np.mean(dist)), max_direction_pair_rms=float(np.max(dist)),
                rank_at_relative_singular_1e_6=len(normalized), effective_rank=erank,
                active_features=int(np.any(x != 0, axis=0).sum()), features=x.shape[1])


def layer_norms(tree):
    norms = {}
    for path, val in jax.tree_util.tree_flatten_with_path(tree)[0]:
        key = jax.tree_util.keystr(path).split(".value")[0]
        norms[key] = float(np.linalg.norm(np.asarray(val, dtype="f8")))
    return norms


def main():
    assert jax.default_backend() == "cpu"
    dry, sources, _, circles, arrays, _, archived, _ = src.fixtures()
    models, hp_mod, _, utils = R.import_official()
    ck = src.PARENT/"final-params.npz"
    assert R.tb.sha256(ck) == src.read(src.PARENT/"verified.json")["checkpoint_sha256"]
    final, hp, _ = R.load_trained_model(ck)
    _, graph, init_params, rest, _ = R.build(R.SMALL, seed=0)
    initial = nnx.merge(graph, init_params, rest)
    large_hp = hp_mod.HParams()
    large = models.load_model(checkpoint_path=R.tb.CKPT, hparams=large_hp)
    render = src.renderer()
    w, g, original = [], [], []
    az = np.deg2rad(ANGLES)
    sources8 = 2*np.stack((np.cos(az), np.sin(az), np.zeros(D)), 1)
    for family in [circles, arrays]:
        for speech in dry[:2]:
            dist = np.linalg.norm(sources8[:, None] - family[0], axis=2).astype("f4")
            w.append(np.array(render(np.repeat(speech[None], D, axis=0), dist)))
            g.append(R.mpe_batch(np.repeat(family[:1], D, axis=0)).astype("f4"))
        d = np.linalg.norm(sources[:8, None] - family[:8], axis=2).astype("f4")
        original.append((render(dry[:8], d), R.mpe_batch(family[:8]).astype("f4")))
    w, g = map(np.concatenate, (w, g))
    truths = np.tile(ANGLES, len(w)//D)
    deltas = jax.tree_util.tree_map(lambda a,b: a-b, nnx.split(final, nnx.Param, ...)[1], init_params)
    result = dict(checkpoint_sha=R.tb.sha256(ck), six_m_sha=R.tb.sha256(Path(R.tb.CKPT)) if Path(R.tb.CKPT).is_file() else str(R.tb.CKPT),
                  parameter_displacement_from_init=layer_norms(deltas), models={})
    out = dict(wave=w, geometry=g, truth=truths)
    labels = np.stack([np.rint((truths+180)/10),np.full(len(w),8),np.full(len(w),4)], axis=1).astype("i4")
    for name,model,h in [("initial",initial,hp),("endpoint",final,hp),("release6m",large,large_hp)]:
        features = utils.get_mag_phase_features(w, hparams=h)
        def infer(f, m):
            t = trace(model,f,m)
            post,_,_,emb = model(f,m,False)
            return t, post, emb
        infer = jax.jit(infer)
        stages = {}
        for i in range(0,len(w),D):
            tensors,post,emb = infer(features[i:i+D],g[i:i+D])
            np.testing.assert_allclose(tensors["posterior"],post,atol=3e-6,rtol=2e-5)
            np.testing.assert_allclose(tensors["representation"],emb,atol=3e-5,rtol=2e-5)
            for k,v in tensors.items():
                stages.setdefault(k,[]).append(np.asarray(v))
        stages = {k:np.concatenate(v) for k,v in stages.items()}
        _,p0,_ = infer(jnp.repeat(features[:1],D,axis=0),np.repeat(g[:1],D,axis=0))
        assert np.array_equal(p0,np.repeat(p0[:1],D,axis=0))
        for k,v in stages.items():
            # All analytic examples retained. Shared geometry/features saved once.
            if k not in ("geometry","magnitude","phase") or name=="initial":
                out[name+"_"+k] = v
        hist = lambda x: np.bincount(x,minlength=38).tolist()
        pred = np.argmax(stages["logits"][:,:37],1)
        full = np.argmax(stages["logits"],1)
        bias = np.asarray(model.dense_azimuth.bias.value)
        mean = stages["logits"].mean(0)
        z = stages["posterior"]
        result["models"][name] = dict(stages={k:measures(v) for k,v in dict(wave=w,**stages).items()},
              forced_hist=hist(pred),full_hist=hist(full), bias=bias.tolist(),bias_winner=int(bias.argmax()),
              margin_of_class23_min=float(np.min(stages["logits"][:,23]-np.delete(stages["logits"],23,1).max(1))),
              mean_logits=mean.tolist(), mean_entropy=float(np.mean(-np.sum(z*np.log(np.maximum(z,1e-38)),1))),
              hits=int(np.sum(src.angle_error(-180+10*pred,truths)<=10)),total=len(w))
        if name=="endpoint":
            for (wav,geom),key in zip(original,("circle_correct","arbitrary_correct")):
                actual=infer(utils.get_mag_phase_features(wav,hparams=h),geom)[0]["logits"]
                np.testing.assert_array_equal(np.argmax(actual,axis=1),archived[key][:8,1])
            gd,params,state=nnx.split(model,nnx.Param,...)
            def loss(par):
                az,di,el,_=R.forward_logits(nnx.merge(gd,par,state),features,g)
                return sum(weight*(-jax.nn.log_softmax(v)[jnp.arange(len(w)),labels[:,i]]).mean()
                           for i,(v,weight) in enumerate([(az,1),(el,1),(di,.5)]))
            result["diagnostic_gradient"]=layer_norms(jax.jit(jax.grad(loss))(params))
    np.savez_compressed(HERE/"tensors.npz", **out)
    (HERE/"trace.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
