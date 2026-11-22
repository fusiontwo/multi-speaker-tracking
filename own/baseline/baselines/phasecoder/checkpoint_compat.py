"""Load published OCDBT arrays when upstream Orbax tree metadata is absent.
No numerical weights, forward pass, or model hyperparameters are changed.
Every upstream state leaf must match an existing array name, shape, and dtype.
"""
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import tensorstore as ts
from flax import nnx
from phasecoder_jax import phasecoder_model,model_hparams

def load_published_ocdbt(path):
    base=Path(path).resolve().as_uri()+'/'
    store=ts.KvStore.open({'driver':'ocdbt','base':base}).result()
    available={k.decode().removesuffix('/.zarray') for k in store.list().result() if k.endswith(b'/.zarray')}
    model=phasecoder_model.PhasecoderModel(nnx.Rngs(params=0),model_hparams.HParams())
    state=nnx.state(model);flat=list(nnx.to_flat_state(state));expected={'.'.join(map(str,key))+'.value' for key,_ in flat}
    if available!=expected:raise ValueError(f'Checkpoint leaf mismatch: missing {expected-available}; extra {available-expected}')
    loaded=[]
    for key,var in flat:
        name='.'.join(map(str,key))+'.value'
        spec={'driver':'zarr','kvstore':{'driver':'ocdbt','base':base,'path':name+'/'}}
        data=np.asarray(ts.open(spec,open=True).result().read().result())
        if tuple(data.shape)!=tuple(var.shape) or data.dtype!=np.dtype('float32'):
            raise ValueError(f'{name}: expected shape {var.shape} and published float32 arrays')
        var.value=jnp.asarray(data);loaded.append((key,var))
    nnx.update(model,nnx.from_flat_state(loaded))
    return model,len(loaded)
