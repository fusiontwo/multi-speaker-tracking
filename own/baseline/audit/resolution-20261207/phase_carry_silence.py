"""Change only the supervision on zero waveforms in the recorded arbitrary-array handoff."""
import hashlib
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "final-20261206"))
import phase as p
from lease import room_for_checkpoint


def run():
    assert jax.default_backend() == "gpu"
    scope, template = p.native.setup()
    r = p.R
    originals = p.read(here/"phase-first-update.json")
    expected = p.read(here/"phase-transition-silence.json")
    assert p.native.sha(p.PARENT) == originals["original_parent_sha256"]
    folder = r.OUT/"carry-silent-supervision"
    folder.mkdir(exist_ok=True)
    cursor = folder/"cursor.json"
    receipt = here/"phase-carry-silence.json"
    bound = dict(parent=p.native.sha(p.PARENT), replay=p.native.sha(here/"phase-first-update.json"),
                 draw_audit=p.native.sha(here/"phase-transition-silence.json"), code=p.native.sha(Path(__file__)),
                 generator=p.native.sha(Path(p.G.__file__)), optimizer=p.native.sha(Path(p.native.__file__)))
    pool = r.load_pool(r.train_pool_files(9,900),threads=1)
    if cursor.exists():
        cur=p.read(cursor)
        assert cur["binding"]==bound and p.native.sha(folder/cur["file"])==cur["sha256"]
    else:
        cur=dict(**p.starting_streams(pool[:600]), step=0, corrected=0, at_original_failure=None,
                 file=None, first_constant=None)
    state=r.tree_load(folder/cur["file"] if cur["file"] else p.PARENT,template)
    src, geo=(p.generator(cur[key]) for key in ("source","geometry"))
    expected_rows={}
    for row in expected["zero_contexts"]:
        expected_rows.setdefault(row["transition_step"],[]).append(row["slot"])
    dev_mics=p.G._gate3d_microphones(np.random.default_rng(73391),128,4)
    dev=p.G._gate3d_source_scene(np.random.default_rng(91173),dev_mics,r.load_pool(r.val_pool_files(64),threads=1),r.grids())

    def measure(params,wave,coords,angles):
        pred=np.concatenate([np.asarray(scope["predict_both"](params,wave[i:i+128],coords[i:i+128])) for i in range(0,len(coords),128)])
        return dict(**p.G._gate3d_azimuth_metrics(pred,angles,r.grids()[0]),
                    class_histogram=np.bincount(pred[:,1],minlength=38).tolist())

    dev_waves=scope["render"](*dev[:2])
    assert hashlib.sha256(b"".join(np.asarray(x).tobytes() for x in dev)).hexdigest()==originals["panels_sha256"]["dev"]
    native_curve=p.read(p.OUT/"carry/curve-0500.json")
    native_losses={row["i"]:row["loss"] for row in native_curve}
    for step in range(cur["step"]+1,4001):
        mics=p.G._gate3d_microphones(geo,128,4)
        b=p.G._gate3d_source_scene(src,mics,pool[:600],r.grids(),label_empty_context=True)
        slots=np.flatnonzero(b[3][:,0]==r.NO_AZ)
        if step<=2504:
            assert slots.tolist()==expected_rows.get(step,[])
        if len(slots):
            wave=scope["render"](b[0][slots],b[1][slots])
            assert not np.asarray(wave).any()
        params,adam,loss=scope["step"](*state,*map(jnp.asarray,b[:4]))
        state=params,adam
        if step in native_losses and not cur["corrected"] and not len(slots):
            np.testing.assert_allclose(float(loss),native_losses[step],rtol=1e-6,atol=1e-6)
        cur["corrected"]+=len(slots)
        if (step>=464 and cur["first_constant"] is None) or step==2503:
            observed=measure(params,scope["render"](*b[:2]),b[2],b[4])
            preds=np.flatnonzero(observed["class_histogram"])
            if len(preds)==1 and cur["first_constant"] is None:
                cur["first_constant"]=dict(step=step,cls=int(preds[0]))
            if step==2503:
                cur["at_original_failure"]=dict(train=observed,dev=measure(params,dev_waves,dev[2],dev[4]))
        if step%250==0 or step==2503:
            if not room_for_checkpoint(folder,p.PARENT.stat().st_size+524288):
                raise SystemExit(75)
            filename="state-b.npz" if cur["file"]=="state-a.npz" else "state-a.npz"
            r.tree_save(folder/filename,state)
            assert next(int(v.count) for v in adam if hasattr(v,"mu"))==98656+step
            cur.update(step=step,source=src.bit_generator.state,geometry=geo.bit_generator.state,
                       file=filename,sha256=p.native.sha(folder/filename),binding=bound)
            r.write_json(cursor,cur)
    panels,_=p.base.panel(scope,4,pool[600:])
    wave,coords,_,truth=panels["unseen"]
    result=measure(state[0],wave,coords,truth)
    old=p.read(p.OUT/"carry/endpoint.json")["unseen"]
    r.write_json(receipt,dict(parent_adam=98656,endpoint_adam=102656,official_updates=0,
        corrected_waveforms=cur["corrected"],first_constant=cur["first_constant"],
        at_original_failure=cur["at_original_failure"],original_cut=originals["crossed"]["2503"],
        independent_utterances_512=dict(original=old,corrected=result),
        independent_dev_clean_128=measure(state[0],dev_waves,dev[2],dev[4]),
        checkpoint_sha256=cur["sha256"],checkpoint=str(folder/cur["file"]),binding=bound))


if __name__=="__main__":
    run()
