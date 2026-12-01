"""Reviewer: regenerate _METADATA by an unmodified Orbax save of the randomly initialised official model (pristine
export) into the scratch folder, and compare with the file added to checkpoint-v1-with-metadata. Also check that
_METADATA holds no array values (only tree structure)."""
import hashlib, json, os, sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['JAX_PLATFORMS'] = 'cpu'
sys.dont_write_bytecode = True
PRI = Path('/home/yereum/speech-official-XyMSS1/src/phasecoder-pristine-7db2e47c')
sys.path.insert(0, str(PRI))
from phasecoder_jax import model_hparams, phasecoder_model  # noqa
from flax import nnx  # noqa
import orbax.checkpoint as ocp  # noqa
scr = Path(sys.argv[1]) / 'metadata-regen'
if scr.exists():
    import shutil; shutil.rmtree(scr)
m = phasecoder_model.PhasecoderModel(rngs=nnx.Rngs(params=0), hparams=model_hparams.HParams())
_, state = nnx.split(m)
c = ocp.StandardCheckpointer(); c.save(str(scr / 'ck'), state); c.wait_until_finished()
mine = (scr / 'ck/_METADATA').read_bytes()
used = Path('/home/yereum/speech-official-XyMSS1/outputs/phasecoder-trackb-20261130/checkpoint-v1-with-metadata/_METADATA').read_bytes()
doc = json.loads(used)
def leaves(o, out):
    if isinstance(o, dict):
        for v in o.values(): leaves(v, out)
    elif isinstance(o, list):
        for v in o: leaves(v, out)
    else:
        out.append(o)
vals = []; leaves(doc, vals)
res = dict(regenerated_sha256=hashlib.sha256(mine).hexdigest(), used_sha256=hashlib.sha256(used).hexdigest(),
           identical=mine == used, top_keys=list(doc.keys()),
           numeric_leaves=sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals),
           largest_string_leaf=max((len(v) for v in vals if isinstance(v, str)), default=0))
print(json.dumps(res, indent=1)); (Path(sys.argv[2]) / 'pc-metadata-regen.json').write_text(json.dumps(res, indent=1))
import shutil; shutil.rmtree(scr)
