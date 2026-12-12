"""Translate the array and its sampled source together, then compare native direct-path PCM."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0,str(root/"recipes"))
import phasecoder_1p5m_gates_20261202 as gate

sys.path.insert(0,str(here.parent/"phasecoder-geometry-followup"))
from continuous_axes import renderer

r = gate.R
previous = "5901cd112"


def previous_scene():
    path = str(Path(gate.__file__).resolve())
    tracked = subprocess.check_output(["git","ls-files","--full-name",path],cwd=root,text=True).strip()
    original = subprocess.check_output(["git","show",f"{previous}:{tracked}"],cwd=root,text=True)
    fn = next(x for x in ast.parse(original).body if getattr(x,"name",None)=="_gate3d_source_scene")
    scope=dict(vars(gate))
    exec(compile(ast.Module(body=[fn],type_ignores=[]),path,"exec"),scope)
    return scope[fn.name]


def measure(mics, pool, seed, offset, old_fn):
    def sample(fn,coords):
        return fn(np.random.default_rng(seed),coords,pool,r.grids())
    old = sample(old_fn,mics)
    old_shifted = sample(old_fn,mics+offset)
    new = sample(gate._gate3d_source_scene,mics)
    shifted = sample(gate._gate3d_source_scene,mics+offset)
    assert all(np.array_equal(a,b) for a,b in zip(old,new,strict=True))
    assert all(np.array_equal(a,b) for a,b in zip(new,shifted,strict=True))
    rng=np.random.default_rng(seed)
    bearing=np.deg2rad(rng.uniform(-180,180,len(mics)))
    distance=rng.uniform(1.,3.,len(mics))
    relative_source=np.column_stack((np.cos(bearing),np.sin(bearing),np.zeros(len(bearing))))*distance[:,None]
    world=relative_source+(mics+offset).mean(axis=1)
    reference=np.linalg.norm(world[:,None]-(mics+offset),axis=2).astype(np.float32)
    np.testing.assert_array_equal(shifted[1],reference)
    measured={}
    native=renderer()
    def render(dry,dist):
        return np.concatenate([np.asarray(native(dry[i:i+8],dist[i:i+8])) for i in range(0,len(dry),8)])
    ref_wave=render(new[0],reference)
    pairs=np.triu_indices(mics.shape[1],k=1)
    true_lag=(reference[:,pairs[0]]-reference[:,pairs[1]])*r.FS/343
    for name,batch in (("old_shifted",old_shifted),("corrected_shifted",shifted)):
        d=batch[1]
        wave=render(batch[0],d)
        lag=(d[:,pairs[0]]-d[:,pairs[1]])*r.FS/343
        measured[name]=dict(n=len(wave),all_channels_pcm_identical=int(np.all(wave==ref_wave,axis=(1,2)).sum()),
            worst_channel_range_error_m=float(np.max(abs(reference-d))),
            worst_pair_delay_error_samples=float(np.max(abs(true_lag-lag))),
            pcm_sha256=hashlib.sha256(wave.tobytes()).hexdigest())
    return dict(measured=measured,centred_all_five_arrays_equal=True,joint_translation_all_five_arrays_equal=True,
                origin_xyz_m=offset,reference_pcm_sha256=hashlib.sha256(ref_wave.tobytes()).hexdigest(),
                original_labels_identical_under_translation=np.array_equal(old[3],old_shifted[3]))


if __name__=="__main__":
    before=previous_scene()
    results={}
    for split,c,seed,offset in (("train-clean-100",4,403,[3.,2.,1.]),("dev-clean",7,681,[-2.,4.,1.5])):
        files=r.train_pool_files(31,12) if c==4 else r.val_pool_files(12)
        voices=r.load_pool(files,threads=1)
        mics=gate._gate3d_microphones(np.random.default_rng(seed+7260),32,c)
        results[split]=dict(measure(mics,voices,seed,offset,before),utterance_ids=[p.stem for p in files])
    roster=r.load_pool(r.val_pool_files(64),threads=1)
    mics=gate._gate3d_microphones(np.random.default_rng(73391),128,4)
    frozen=gate._gate3d_source_scene(np.random.default_rng(91173),mics,roster,r.grids())
    digest=hashlib.sha256(b"".join(np.asarray(v).tobytes() for v in frozen)).hexdigest()
    assert digest==json.loads((here/"phase-first-update.json").read_bytes())["panels_sha256"]["dev"]
    out=here/"phase-freefield-origin.json"
    tmp=out.with_suffix(".pending")
    tmp.write_text(json.dumps(dict(original_revision=previous,renderer="native gate3d JAX CPU",historical_128_dev_inputs_sha256=digest,results=results),indent=1)+"\n")
    tmp.replace(out)
