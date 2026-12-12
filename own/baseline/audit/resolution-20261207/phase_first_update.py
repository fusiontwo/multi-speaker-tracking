"""Cross the first historical constant train batch with its neighboring weights and an independent physical batch."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"final-20261206"))
import phase as p


def replay():
    scope, template = p.native.setup()
    r = p.R
    files = r.train_pool_files(9,900)
    pool = r.load_pool(files)
    assert len(pool) == len(files) and len(files) >= 600
    state = r.tree_load(p.PARENT, template)
    initial = p.starting_streams(pool[:600])
    src, geo = (p.generator(initial[k]) for k in ("source","geometry"))
    output = here/"phase-first-update.json"
    target = p.read(p.OUT/"carry/cursor.json")["first_constant"]
    cut = target["update"]
    assert cut == 2503
    archive = {}
    for i in (1,250,500,750,1000,1250,1500,1750,2000,2250,2500,2750):
        for row in p.read(p.OUT/"carry"/f"curve-{i:04d}.json"):
            archive[row["i"]] = row
    streams, states, assays, ids = {}, {}, {}, {}
    grids = r.grids()

    @jax.jit
    def forward(params,wave,mpe):
        model = scope["nnx"].merge(scope["gd"], params, scope["rest"])
        x = scope["ut"].get_mag_phase_features(wave, hparams=scope["hp"])
        return r.forward_logits(model, x, mpe)

    def metrics(params, panel):
        dry, distance, coords, labels, az = panel
        wave = scope["render"](dry,distance)
        azim, dist, elev, latent = map(np.asarray, forward(params, wave, coords))
        probs = np.exp(azim - np.max(azim,axis=1,keepdims=True))
        probs /= probs.sum(axis=1,keepdims=True)
        label=azim.argmax(1)
        forced=azim[:,:r.NO_AZ].argmax(1)
        error=np.abs((grids[0][forced]-az+180)%360-180)
        return dict(hist=np.bincount(label,minlength=38).tolist(), correct10=int((error<=10).sum()),
            latent_sd=float(latent.std(0).mean()),logit_sd=float(azim.std(0).mean()),
            entropy=float(np.mean(-(probs*np.log(np.maximum(probs,1e-30))).sum(1))),
            label_hist=np.bincount(labels[:,0],minlength=38).tolist())

    for step in range(1, cut+2):
        mics = p.G._gate3d_microphones(geo,p.B,4)
        if step >= cut-1:
            observed = copy.deepcopy(src)
            observed.uniform(-180,180,p.B)
            observed.uniform(1.,3.,p.B)
            examples=[]
            for _ in range(p.B):
                i = int(observed.integers(600))
                offset = int(observed.integers(0,len(pool[i])-r.FRAME+1))
                examples.append([str(files[i]),offset])
            ids[step]=examples
        b = p.G._gate3d_source_scene(src,mics,pool[:600],grids)
        if step >= cut-1:
            assert observed.bit_generator.state == src.bit_generator.state
            streams[step]=b
            states[step-1]=state[0]
        before=state
        new, adam, loss = scope["step"](*state, *map(jnp.asarray, b[:4]))
        state=(new,adam)
        if step%250 == 0 or step==1 or step>=cut-1:
            np.testing.assert_allclose(float(loss),archive[step]["loss"],rtol=1e-6,atol=1e-6)
        if step==cut:
            moment=next(v for v in adam if hasattr(v,"mu"))
            previous=next(v for v in before[1] if hasattr(v,"mu"))
            beta=r.CFG["adamw"]["b1"]
            def norm(tree):
                return float(jnp.sqrt(sum(jnp.vdot(x,x) for x in jax.tree.leaves(tree))))
            for key in new.keys():
                grad=jax.tree.map(lambda x,y:(y-beta*x)/(1-beta),previous.mu[key],moment.mu[key])
                delta=jax.tree.map(lambda x,y:y-x,before[0][key],new[key])
                assays[str(key)]=dict(grad_norm=norm(grad),update_norm=norm(delta),moment1_norm=norm(moment.mu[key]))
    states[cut+1]=state[0]
    voices=r.load_pool(r.val_pool_files(64))
    rnd=p.G._gate3d_microphones(np.random.default_rng(73391),p.B,4)
    streams["dev"]=p.G._gate3d_source_scene(np.random.default_rng(91173),rnd,voices,grids)
    matrix={str(t):{str(b):metrics(params,panel) for b,panel in streams.items()} for t,params in states.items()}
    for step in (cut-1,cut,cut+1):
        assert matrix[str(step)][str(step)]["hist"]==archive[step]["hist"]
    before,after=states[cut-1],states[cut]
    controls={}
    for index in (0,1):
        def swap(path,x,y):
            return y if path[0].key=="transformer_block_list" and path[1].key==index else x
        for label,base,donor in (("apply",before,after),("revert",after,before)):
            graft=jax.tree_util.tree_map_with_path(swap,base,donor)
            controls[f"{label}_block{index}"]={str(i):metrics(graft,streams[i]) for i in (cut,"dev")}
    hashes={str(k):hashlib.sha256(b"".join(np.asarray(x).tobytes() for x in v)).hexdigest() for k,v in streams.items()}
    result=dict(parent_step=98656, transition_step=cut, target_adam=98656+cut,
                original_constant=target, original_parent_sha256=hashlib.sha256(p.PARENT.read_bytes()).hexdigest(),
                sample_offsets=ids,panels_sha256=hashes,parameter_groups=assays, crossed=matrix, interventions=controls)
    output.write_text(json.dumps(result,indent=1)+"\n")


if __name__=="__main__":
    replay()
