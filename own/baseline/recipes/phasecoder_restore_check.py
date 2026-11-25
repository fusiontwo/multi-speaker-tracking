"""Compare the actual post-merge inference state byte-for-byte with each released OCDBT tensor."""
import hashlib
import json
from pathlib import Path
import numpy as np
import tensorstore as ts
from flax import nnx
from phasecoder_jax import checkpoint_utils

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
net=checkpoint_utils.load_model()
ckpt=root/'src/phasecoder/checkpoints/v1'
store=ts.KvStore.open({'driver':'ocdbt','base':ckpt.as_uri()+'/'}).result()
state=nnx.state(net)
rows=[]
for path,var in nnx.to_flat_state(state):
    key='.'.join(map(str,path))+'.value'
    use=np.asarray(var.get_value())
    saved=ts.open({'driver':'zarr','kvstore':store.spec().to_json(),'path':key},open=True).result().read().result()
    assert saved.dtype==use.dtype and saved.shape==use.shape
    actual=hashlib.sha256(use.tobytes()).hexdigest()
    expected=hashlib.sha256(saved.tobytes()).hexdigest()
    assert actual==expected,key
    rows.append(dict(key=key,shape=list(use.shape),dtype=str(use.dtype),sha256=actual))
heads=[r for r in rows if r['key'].startswith('dense_azimuth')]
assert len(heads)==2
entry=dict(checkpoint='checkpoints/v1',tensors=len(rows),learnable_parameters=sum(int(np.prod(r['shape'])) for r in rows if not r['key'].endswith('.pe.value')),head=heads,all_tensors=rows)
(root/'outputs/phase-restore-check.json').write_text(json.dumps(entry,indent=2)+'\n')
print(entry['tensors'],entry['learnable_parameters'],heads)
