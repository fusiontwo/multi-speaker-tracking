"""Invert individual saved G3 spatial projector outputs without access to target classes."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from measure import C, GEM, read, sha


def recover(model, observed):
    x=torch.zeros((len(observed),256),requires_grad=True)
    opt=torch.optim.LBFGS([x],max_iter=120,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-12)
    def closure():
        opt.zero_grad()
        reconstructed=model(x)
        loss=(observed-reconstructed).square().sum()/len(observed)
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        residual=(model(x)-observed).norm(dim=1)/observed.norm(dim=1).clamp(min=1)
    return x.detach().numpy(),residual.numpy()


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    adapter=read(GEM/'kv/g3-training.json')
    assert sha(Path(adapter['checkpoint']))==adapter['sha256']
    ck=torch.load(adapter['checkpoint'],weights_only=False,map_location='cpu')
    model=nn.Sequential(nn.Linear(256,2048),nn.GELU(),nn.Linear(2048,2048))
    model.load_state_dict({k.removeprefix('net.'):v for k,v in ck['proj'].items()},strict=True)
    model.eval().requires_grad_(False)
    del ck
    head=np.load(HERE/'azimuth-head.npz',allow_pickle=False)
    direction=lambda a:(a.astype('f8')@head['kernel'].astype('f8')+head['bias']).argmax(axis=1)
    groups=[(folder,name) for folder,name in [('data','test'),('controls','test-rot90')]]
    origins=[(np.load(C.OUT/f'{folder}/emb-{name}.npy',mmap_mode='r'),read(C.OUT/f'{folder}/index-{name}.json')) for folder,name in groups]
    tokens=[];metadata=[];original=[]
    proof=read(HERE/'measured.json')
    for row in proof['rows']:
        if row['split']!='test':
            continue
        for mode,(emb,index) in zip(('nominal','plus90'),origins,strict=True):
            if mode=='plus90' and row['task']=='T4':
                continue
            o,k=index[row['id']]['offset'],index[row['id']]['K']
            e=emb[o:o+k+1].astype('f4')
            x=np.repeat(e[-1:],C.N_SPATIAL,axis=0);x[:k]=e[:-1]
            with torch.no_grad():
                projected=model(torch.from_numpy(x)[None]).flatten(0,1)
            assert hashlib.sha256(projected.numpy().tobytes()).hexdigest()==row[mode+'_projected_sha256']
            for s in row['source']:
                frames=s[mode]['frames']
                if not frames:continue
                middle=len(frames)//2
                f=frames[middle]
                meta=dict(task=row['task'],scene=row['id'],speaker=s['speaker'],window=f,mode=mode,
                          bearing=(s['az']+90*(mode=='plus90'))%360,native=s[mode]['classes'][middle])
                assert direction(x[f:f+1])[0]==meta['native']
                tokens.append(projected[f]);original.append(x[f]);metadata.append(meta)
    y=torch.stack(tokens)
    positive,r1=recover(model,y)
    rounded,r2=recover(model,y.bfloat16().float())
    zero,_=recover(model,torch.zeros_like(y[:2]))
    assert np.array_equal(zero[0],zero[1])
    for m,x,base,alt,a,b in zip(metadata,original,positive,rounded,r1,r2,strict=True):
        m.update(recovered_fp32=int(direction(base[None])[0]),recovered_bf16=int(direction(alt[None])[0]),
                 relative_input_error_fp32=float(np.linalg.norm(x-base)/np.linalg.norm(x)),
                 relative_input_error_bf16=float(np.linalg.norm(x-alt)/np.linalg.norm(x)),
                 relative_projector_error_fp32=float(a),relative_projector_error_bf16=float(b))
    item=dict(examples=metadata,positive_hits=sum(m['recovered_fp32']==m['native'] for m in metadata),
              bf16_hits=sum(m['recovered_bf16']==m['native'] for m in metadata),n=len(metadata),
              repeated_zero_class=int(direction(zero)[0]),adapter_sha256=adapter['sha256'],
              registration_sha256=sha(HERE/'projector-registration.md'),code_sha256=sha(Path(__file__)),
              original_evidence_sha256=sha(HERE/'measured.json'))
    path=HERE/'projector-result.json';s=json.dumps(item,indent=1,allow_nan=False)+'\n'
    if path.exists():assert path.read_text()==s
    else:
        tmp=path.with_suffix('.pending');tmp.write_text(s);tmp.replace(path)

if __name__=='__main__':
    main()
