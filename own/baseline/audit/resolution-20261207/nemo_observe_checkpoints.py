"""Record cache and posterior hashes from the control's own normal checkpoint operations."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import torch

here=Path(__file__).resolve().parent
side=sys.argv[1]
recordings=json.loads((here/"nemo-stream"/side/"trace.json").read_bytes())["ids"]
folder=here/("nemo-stable-full" if os.environ.get("NEMO_FULL_STABLE_KERNELS") == "1" else "nemo-full")/side/"steps"


def signature(tensor):
    values=tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return dict(shape=list(tensor.shape),dtype=str(tensor.dtype),sha256=hashlib.sha256(values).hexdigest())


def observe(saved):
    if not isinstance(saved,dict) or "binding" not in saved or "input_sha256" not in saved or "updates" not in saved:
        return
    assert saved["binding"]["side"]==side
    state,prediction=saved["result"]
    assert prediction.shape[0]==len(recordings)
    components={}
    for name in ("spkcache","spkcache_lengths","spkcache_preds","spkcache_compressed",
                 "fifo","fifo_lengths","fifo_preds","spk_perm","mean_sil_emb","n_sil_frames"):
        value=getattr(state,name,None)
        components[name]=signature(value) if torch.is_tensor(value) else value
    row=dict(updates=saved["updates"],input_sha256=saved["input_sha256"],state=components,
             posterior={uid:signature(prediction[i]) for i,uid in enumerate(recordings)})
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{saved["updates"]:05d}.json'
    if path.exists():
        assert json.loads(path.read_bytes())==row
    else:
        pending=path.with_suffix(".pending")
        pending.write_text(json.dumps(row,indent=1)+"\n")
        pending.replace(path)


save,load=torch.save,torch.load
def recording_save(value,*args,**kwargs):
    result=save(value,*args,**kwargs)
    observe(value)
    return result


def recording_load(*args,**kwargs):
    value=load(*args,**kwargs)
    observe(value)
    return value


if __name__=="__main__":
    torch.save,torch.load=recording_save,recording_load
    script=here/"nemo_full.py"
    sys.argv=[str(script),side]
    runpy.run_path(str(script),run_name="__main__")
