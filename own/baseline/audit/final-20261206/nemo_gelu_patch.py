"""Cross the observed A→B BF16 GELU triples inside the 0.32-second native first update."""
import json
from pathlib import Path
import numpy as np
import torch

def install(model_class,trace,here,folder,kind):
    native=here/'nemo'
    assert kind in ('first','all') and not (folder/'outcome.json').exists()
    values=[np.load(native/k/'numeric'/v) for k,v in [('A','inputs.npy'),('A','output.npy'),('B','output.npy')]]
    def codes(a):
        bits=a.astype(np.float32).view(np.uint32)
        assert not np.any(bits&65535)
        return bits>>16
    x,a,b=map(codes,values)
    changed=a!=b
    table=np.unique(np.stack([x[changed],a[changed],b[changed]],axis=1),axis=0)
    assert len(table)==len(np.unique(table[:,0])) and changed.sum()==1605
    measured={}
    original=model_class.restore_from
    def build(*args,**kwargs):
        model=original(*args,**kwargs)
        for name,module in model.named_modules():
            if not isinstance(module,torch.nn.GELU) or kind=='first' and name!='encoder.layers.0.ffn.net.1':continue
            assert module.approximate=='none'
            def hook(mod,inputs,out,label=name):
                assert inputs[0].dtype==out.dtype==torch.bfloat16
                code=inputs[0].view(torch.int16)
                actual=out.view(torch.int16)
                target=actual.clone()
                count=bad=0
                signed=lambda v:int(v)-65536 if int(v)>=32768 else int(v)
                for xc,ac,bc in table:
                    m=code==signed(xc)
                    ok=m & (actual==signed(ac))
                    bad+=int((m & ~ok).sum())
                    count+=int(ok.sum())
                    target[ok]=signed(bc)
                measured[label]=dict(replaced=count,unexpected_output=bad)
                return target.view(torch.bfloat16)
            module.register_forward_hook(hook)
        step=model.forward_streaming_step
        def capture(*args,**kwargs):
            result=step(*args,**kwargs)
            posterior=result[1].detach().cpu().to(torch.float32)
            assert posterior.shape==(16,24,8)
            np.save(folder/'posterior.npy',posterior.numpy(),allow_pickle=False)
            return result
        model.forward_streaming_step=capture
        return model
    model_class.restore_from=staticmethod(build)
    return table,measured

def finish(trace,here,folder,kind,table,measured):
    source=trace.study.load(folder/'trace.json')
    inputs={};bound={}
    preds=torch.from_numpy(np.load(folder/'posterior.npy'))
    assert measured['encoder.layers.0.ffn.net.1']['replaced']==1605
    for side in ('A','B'):
        orig=trace.study.load(here/'nemo'/side/'trace.json')
        assert orig['ids']==source['ids']
        inputs[side]=dict(chunk=source['chunk']==orig['chunk'],initial=source['initial']==orig['initial'])
        prior=torch.load(trace.study.original(side)/'predictions.pt',mmap=True,map_location='cpu',weights_only=True)
        assert prior['metadata']['recording_ids']==source['ids']
        ref=torch.stack([v[0,:24] for v in prior['predictions']]).float()
        dif=(preds-ref).abs()
        bound[side]=dict(matching_recordings=int((dif.reshape(16,-1).max(1).values==0).sum()),
                         differing_elements=int((dif!=0).sum()),max_abs=float(dif.max()))
    assert all(all(v.values()) for v in inputs.values())
    trace.study.dump(folder/'outcome.json',dict(layer_scope=kind,from_native_chunk_only=table.tolist(),
           inputs=inputs,compared_to_archived_first_posterior=bound,local_replacements=measured))
