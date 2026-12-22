"""Export exact state and run both upstream and local forward passes on same arrays."""
from pathlib import Path
import importlib.util
import sys

import numpy as np
from flax import nnx

base = Path(__file__).resolve().parents[3] / "baseline/.artifacts/src"
sys.path.insert(0, str(base / "phasecoder"))
from phasecoder_jax import checkpoint_utils, phasecoder_model, utils

model = checkpoint_utils.load_model()
w = {".".join(map(str, p)): np.asarray(v[...]) for p, v in nnx.to_flat_state(nnx.state(model))}
np.savez("models/phaseweights.npz", **w)
print("params",sum(v.size for k,v in w.items() if not k.endswith(".pe")))
# Load pinned unmodified upstream forward. Bind only its __call__ to restored parameters.
src = base / "phasecoder-pristine-7db2e47c/phasecoder_jax/phasecoder_model.py"
spec = importlib.util.spec_from_file_location("phasecoder_jax.original", src)
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)
rng = np.random.default_rng(221)
wav = rng.standard_normal((4,4000,4)).astype(np.float32)*.04
xyz = rng.uniform(-.06,.06,(4,3))
mpe = phasecoder_model.arbitrary_mic_geometry_embeddings(xyz).astype(np.float32)[None]
z = utils.get_mag_phase_features(wav)
d = dict(wav=wav, xyz=xyz, mpe=mpe, z=np.concatenate(np.split(z,2,axis=-1),axis=2).transpose(0,1,3,2))
for name, module in [('repeat',orig),('tile',phasecoder_model)]:
    outputs = module.PhasecoderModel.__call__(model, z, mpe, train=False)
    d.update({name+"_"+k:np.asarray(v) for k,v in zip(("az","dist","el","emb"),outputs)})
np.savez("results/raw/phase_ref.npz", **d)
