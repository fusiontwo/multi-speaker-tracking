"""Run the original decoder layer on CUDA in smaller independent minibatches."""
import torch
from transformers.cache_utils import DynamicCache

class StreamedBlock(torch.nn.Module):
    def __init__(self,block,index,token_budget=900):
        super().__init__()
        self.block=block
        self.index=index
        self.token_budget=token_budget
        self.attention_type=block.attention_type

    def forward(self,hidden,**kwargs):
        batch,tokens,_=hidden.shape
        cache=kwargs["past_key_value"]
        cache.append_new_layers(self.index)
        stored=cache.layers[self.index]
        # A CUDA-resident copy of this one block serves all rows. All rows have
        # their own fully isolated KV state, mask, positions and residuals.
        weights={name:value.cuda() for name,value in self.block.named_parameters()}
        outputs,keys,values=[],[],[]
        context=tokens+(stored.keys.shape[-2] if stored.keys is not None else 0)
        step=max(1,self.token_budget//context)
        for lo in range(0,batch,step):
            sl=slice(lo,min(lo+step,batch))
            def select(t):
                if t is None: return None
                return (t[sl] if t.shape[0]==batch else t).cuda()
            subcache=DynamicCache()
            subcache.append_new_layers(self.index)
            layer=subcache.layers[self.index]
            if stored.keys is not None:
                layer.keys=stored.keys[sl].cuda()
                layer.values=stored.values[sl].cuda()
            args=kwargs|dict(past_key_value=subcache,position_ids=select(kwargs["position_ids"]),
                      attention_mask=select(kwargs["attention_mask"]),cache_position=kwargs["cache_position"].cuda(),
                      position_embeddings=tuple(select(x) for x in kwargs["position_embeddings"]))
            out=torch.func.functional_call(self.block,weights,(hidden[sl].cuda(),),args)
            outputs.append(out.cpu());keys.append(layer.keys.cpu());values.append(layer.values.cpu())
        stored.keys=torch.cat(keys)
        stored.values=torch.cat(values)
        return torch.cat(outputs)
