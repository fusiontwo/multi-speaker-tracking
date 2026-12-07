"""Compare CPU FP32 inverse transforms for identical decoder spectra with batch sizes one and eight."""
from pathlib import Path
import json
import sys
from unittest.mock import patch
import torch
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"followup-20261205"))
import batch_eight as b

def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result={}
    native=torch.istft
    for subset in sorted(p.name for p in (b.score.DATA/"extracted").iterdir() if p.is_dir()):
        n=10 if subset.startswith("10") else 9 if subset.startswith("9") else 8
        cfg=b.score.TREE/"experiments"/("spatex_variable"+(f"_budget{n}" if n>8 else ""))/"config.json"
        opts=b.read(cfg)["test_data"]
        ds=b.SavedTSETestset(str(b.score.get_subset_path(subset)),max_n_mics=n,**{k:opts[k] for k in ("alpha","d_model","azim_type")})
        model=b.load_model(str(cfg),str(b.score.TREE/"checkpoints/spatex_variable.pt"),"cpu").eval()
        mix,gt,en,cue,mask,xyz,_=b.unpack_batch(b.array_agnostic_collate_fn([ds[0]]),"cpu")
        def compare(z,**kw):
            data={}
            for mode in ["native","projected"]:
                x=z.clone(memory_format=torch.preserve_format)
                if mode=="projected":
                    x.imag[:,0]=0
                    x.imag[:,-1]=0
                group=torch.empty_strided((8*len(z),*z.shape[1:]),z.stride(),dtype=z.dtype)
                for i in range(8):group[i*len(z):(i+1)*len(z)]=x
                one=native(x,**kw)
                eight=native(group,**kw)[:len(x)]
                data[mode]=dict(changed=int((one!=eight).sum()),max_abs=float((one-eight).abs().max()))
            result[subset]=dict(scene=ds.indices[0],shape=list(z.shape),stride=list(z.stride()),
                                dc_imag=float(z.imag[:,0].abs().max()),nyquist_imag=float(z.imag[:,-1].abs().max()),modes=data)
            return native(z,**kw)
        with torch.inference_mode(),patch.object(torch,"istft",compare):
            model(mix,None,en,cue,mic_mask=mask,mic_xyz=xyz)
        del model
    (here/"spatex-cpu-fft.json").write_text(json.dumps(result,indent=1)+"\n")

if __name__=="__main__":run()
