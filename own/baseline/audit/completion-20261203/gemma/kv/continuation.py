"""Compare the last cached and uncached outputs across the real sliding boundary."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from layers import mg,nn,np,torch,tensor,snap,install,Gemma3nTextConfig
from transformers.cache_utils import DynamicCache

def run(d,c,cfg):
    def load(i):
        m=mg.Gemma3nTextAttention(cfg,i).eval()
        m.load_state_dict({k:torch.from_numpy(np.array(tensor(f'model.language_model.layers.{i}.self_attn.'+k))).view(torch.bfloat16).float()
                           for k in m.state_dict()})
        return m
    p,cmod=load(d),load(c)
    text=nn.Module()
    text.layers=[SimpleNamespace(self_attn=SimpleNamespace(layer_idx=i,is_kv_shared_layer=False)) for i in range(cfg.num_hidden_layers)]
    for i,m in ((d,p),(c,cmod)):
        text.layers[i]=SimpleNamespace(self_attn=m)
    bank=install(text)
    n=cfg.sliding_window+2
    x=torch.randn(1,n,cfg.hidden_size);y=torch.randn_like(x)
    pos=torch.arange(n)
    theta=10000.0 if p.is_sliding else 1000000.0
    base=theta**(-torch.arange(0,cfg.head_dim,2).float()/cfg.head_dim)
    phase=torch.outer(pos.float(),base).repeat(1,2)[None]
    causal=(pos[:,None]>=pos[None,:])
    if p.is_sliding:causal &= pos[:,None]-pos[None,:]<cfg.sliding_window
    mask=torch.where(causal,0.,-float('inf'))[None,None]
    assert causal[-1].sum().item()==(cfg.sliding_window if p.is_sliding else n)
    def pair(start,stop,cache):
        bank.clear()
        kwargs=dict(position_embeddings=(phase[:,start:stop].cos(),phase[:,start:stop].sin()),
                    attention_mask=mask[:,:,start:stop,:stop],cache_position=pos[start:stop],past_key_value=cache)
        p(x[:,start:stop],**kwargs)
        return cmod(y[:,start:stop],**kwargs)[0]
    with torch.no_grad():
        full=pair(0,n,None)[:,-1]
        cache=DynamicCache()
        pair(0,n-1,cache)
        last=pair(n-1,n,cache)[:,-1]
    torch.testing.assert_close(last,full,atol=2e-4,rtol=1e-4)
    return dict(donor=d,consumer=c,sliding=p.is_sliding,slots=n,last_token_attends=int(causal[-1].sum()),
                max_abs_delta=(last-full).abs().max().item(),cache_positions=cache.get_seq_length(d))
if __name__=='__main__':
    torch.set_num_threads(2);torch.manual_seed(1203)
    cfg=Gemma3nTextConfig.from_pretrained(str(snap),local_files_only=True)
    cfg._attn_implementation='eager'
    rows=[run(d,c,cfg) for d,c in ((18,20),(19,24))]
    path=HERE/'continuation.pending';path.write_text(json.dumps(rows,indent=2)+'\n');path.replace(HERE/'continuation.json')
    print(rows)
