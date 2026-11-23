"""Exercise the upstream Orbax loader and identify the exact checkpoint format boundary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from flax import nnx
import orbax.checkpoint as ocp

from baselines.phasecoder.extractor import VENDOR, PhaseCoderExtractor
from experiments.independent_paths import AUDIT
from evaluation.io import digest
import sys
sys.path.insert(0,str(VENDOR))
from phasecoder_jax import checkpoint_utils, model_hparams, phasecoder_model


def main():
    released = (VENDOR / 'checkpoints/v1').resolve()
    out = AUDIT / 'phasecoder'
    out.mkdir(parents=True, exist_ok=True)
    record = dict(author_loader=digest(checkpoint_utils.__file__),
                  release_files=sorted(p.name for p in released.iterdir()))
    compat = PhaseCoderExtractor()
    record['release_checkpoint_sha256'] = compat.checkpoint_sha256
    try:
        native = checkpoint_utils.load_model(released)
    except Exception as exc:
        record['direct_error'] = f'{type(exc).__name__}: {exc}'
        native = None
    with TemporaryDirectory(prefix='phase-metadata-',dir='/dev/shm') as tmp:
        if native is None:
            root = Path(tmp)
            template = phasecoder_model.PhasecoderModel(nnx.Rngs(params=321), model_hparams.HParams())
            _, shape_tree = nnx.split(template)
            with ocp.StandardCheckpointer() as saver:
                saver.save(root/'template',shape_tree)
                saver.wait_until_finished()
            merged=root/'release'
            merged.mkdir()
            for item in released.iterdir():
                (merged/item.name).symlink_to(item)
            added = {}
            for name in ('_METADATA','_CHECKPOINT_METADATA'):
                if not (merged/name).exists() and (root/'template'/name).is_file():
                    src=root/'template'/name
                    (merged/name).write_bytes(src.read_bytes())
                    added[name] = digest(src)
            record['metadata_only_overlay']=added
            try:
                native = checkpoint_utils.load_model(merged)
            except Exception as exc:
                record['overlay_error']=f'{type(exc).__name__}: {exc}'
        if native is not None:
            local_leaves=dict(nnx.to_flat_state(nnx.state(compat.model)))
            official_leaves=dict(nnx.to_flat_state(nnx.state(native)))
            assert local_leaves.keys()==official_leaves.keys()
            diffs = [float(np.abs(np.asarray(v[...])-np.asarray(official_leaves[k][...])).max()) for k,v in local_leaves.items()]
            record.update(leaves=len(diffs),weight_max_abs=max(diffs))
            assert max(diffs)==0
            sample=np.random.default_rng(3107).normal(0,.1,size=(1,4000,3)).astype('float32')
            geom=np.array([[0,0,0],[.03,.01,0],[-.02,.03,.02]],dtype='float32')
            feats=compat._features(sample);h=compat._geometry(geom)
            a=compat._step(compat.model,feats,h);b=checkpoint_utils.eval_step(native,feats,h)
            record['four_outputs_max_abs']=[float(np.abs(np.asarray(x)-np.asarray(y)).max()) for x,y in zip(a,b,strict=True)]
            assert max(record['four_outputs_max_abs'])==0
    (out/'native_restore.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record), flush=True)


if __name__=='__main__':
    main()
