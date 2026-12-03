"""Post-hoc short-history interventions on block 3's depthwise convolution."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import measure as m
from measure import torch, np, F, json


def arm(module,original,inputs,mode):
    x,=inputs
    layer=module.conv
    k=layer.kernel_size[0]
    assert k==16 and layer.groups==x.shape[1] and layer.padding==(k-1,)
    def point(x,w):
        return F.conv1d(x,w,layer.bias,groups=layer.groups)
    if mode=="current_tap":
        return point(x,layer.weight[:,:,-1:])
    out=point(x,layer.weight.sum(-1,keepdim=True))
    # Prior to the first complete window the native input is zero padded on the left.
    for t in range(k-1):
        out[:,:,t:t+1]=point(x[:,:,t:t+1],layer.weight[:,:,-t-1:].sum(-1,keepdim=True))
    return out


def main():
    assert m.MODE=="A"
    m.prior.limits()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model=m.load_model()
    primary=m.prior.read(m.OUT/"A.json")
    assert primary["environment"]["checkpoint_sha256"]==m.prior.sha(m.prior.CKPT)
    results={}
    with torch.no_grad():
        for uid in m.prior.SELECT:
            if not m.file(uid,"b2").exists():
                ds=m.dataset()
                m.capture(model,ds,uid)
                del ds
            x=torch.from_numpy(np.load(m.file(uid,"b2")))
            labels=np.load(m.file(uid,"labels"))
            ref=primary["records"][uid]["block3"]
            assert m.digest(x)==ref["input_sha256"]
            block,fourth=model.enc.encoder.layers[2:4]
            ff,ret,conv,ff2,norm=block.sequential
            h=ret(ff(x))
            assert m.digest(h[0,:len(labels)])==ref["sublayers"]["retention"]["sha256"]
            results[uid]={}
            for mode in ("native","current_tap","repeat_current","bypass"):
                if mode=="bypass":
                    z=h
                elif mode=="native":
                    z=conv(h)
                else:
                    target=conv.module.sequential[4]
                    hook=target.register_forward_hook(lambda mod,args,out:arm(mod,out,args,mode))
                    try:
                        z=conv(h)
                    finally:
                        hook.remove()
                b3=norm(ff2(z))
                b4=fourth(b3)
                if mode=="native":
                    assert m.digest(z[0,:len(labels)])==ref["sublayers"]["convolution"]["sha256"]
                    assert m.digest(b3[0,:len(labels)])==ref["sublayers"]["norm"]["sha256"]
                    assert m.digest(b4)==primary["records"][uid]["capture"]["official_encoder"]["b4"]["sha256"]
                results[uid][mode]={k:m.probed(v,labels) for k,v in (("convolution",z),("b3",b3),("b4",b4))}
    data=dict(records=results,gaps={mode:{k:results["IB4001"][mode][k]["adjusted"]-results["IB4002"][mode][k]["adjusted"]
              for k in ("convolution","b3","b4")} for mode in results["IB4001"]},
              checkpoint_sha256=m.prior.sha(m.prior.CKPT),primary_sha256=m.prior.sha(m.OUT/"A.json"),
              followup_protocol_sha256=m.prior.sha(m.HERE/"CONV_CONTROL.md"),script_sha256=m.prior.sha(Path(__file__)),
              limits=m.prior.limits())
    with (m.OUT/"convolution.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")

if __name__=="__main__":
    main()
