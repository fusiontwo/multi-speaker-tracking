"""Recover only frozen inputs and labels. Match their prior raw byte hashes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as c
sys.path.insert(0,str(c.HERE.parent))
# The original helper reads its mode and output directories from argv at import.
sys.argv[1:]=["A",str(c.PAYLOAD),str(c.HERE)]
import measure as m
import numpy as np
import torch
import torch.nn.functional as F


def main():
    m.prior.limits()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    c.PAYLOAD.mkdir(exist_ok=True)
    proof=c.cpu_source()
    ds=m.dataset()
    model=m.load_model().eval()
    enc=model.enc.encoder
    inventory={}
    with torch.no_grad():
        for uid in c.MEETINGS:
            rec=proof["records"][uid]
            idx,=[i for i,(r,*_) in enumerate(ds.chunk_indices) if r==uid]
            x,lab,r=ds[(idx,0)]
            assert uid==r and len(x)==rec["capture"]["length"] and m.digest(x)==rec["capture"]["features_sha256"]
            h=F.pad(x[None],(0,0,0,(-len(x))%model.recurrent_chunk_size))
            h=enc.layer_norm(enc.input_projection(h))
            for layer in enc.layers[:2]:
                h=layer(h)
            arrays={"block2":h.numpy(),"window":x[:1000].numpy(),"labels":lab.numpy().astype(bool)}
            expect={"block2":rec["block3"]["input_sha256"],"window":rec["decoder"]["feature_sha256"],
                    "labels":rec["capture"]["labels_sha256"]}
            inventory[uid]={}
            for key,value in arrays.items():
                path=c.arraypath(uid,key)
                assert m.digest(value)==expect[key], (uid,key)
                with path.open("xb") as f:
                    np.save(f,value,allow_pickle=False)
                inventory[uid][key]=dict(raw_sha256=expect[key],npy_sha256=c.sha(path),shape=list(value.shape))
    c.publish(c.HERE/"inputs.json",dict(utc=c.now(),official_cpu_receipt_sha256=c.sha(c.A),
              checkpoint_sha256=c.sha(c.CKPT),records=inventory,limits=m.prior.limits()))


if __name__=="__main__":
    main()
