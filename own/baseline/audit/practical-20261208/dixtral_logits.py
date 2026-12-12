"""Stream one native decoder layer at a time on CPU for two teacher-forced acoustic counterfactuals."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding, apply_rotary_pos_emb,
)

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from dixtral_encoder import root, load_encoder


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    config, encoder, projector = load_encoder()
    weights = root/'.artifacts/models/dixtral'
    folder = root/'audit/completion-20261203/dixtral/run-mq68ljcc'
    mapping = json.loads((weights/'model.safetensors.index.json').read_text())['weight_map']
    def weight(key):
        with safe_open(weights/mapping[key],framework='pt',device='cpu') as shard:
            return shard.get_tensor(key)
    capture = json.loads((folder/'observed-inputs.json').read_text())['calls']
    def row(i, name):
        spec = capture[i][name]
        path = folder/spec['path']
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==spec['file_sha256']
        value = torch.from_numpy(np.load(path)).view(getattr(torch,spec['dtype'].split('.')[-1])).reshape(spec['shape'])
        return value.reshape(2,-1,*value.shape[1:])[i]
    records = [json.loads(line) for line in (folder/'generated.jsonl').read_text().splitlines()]
    captured = [r['continuation'] for r in records if r['speaker']=='Beth']
    plaza = captured[1]
    assert plaza[47:58]*4==plaza[47:91]
    prompt = row(0,'input_ids').flatten()
    assert torch.equal(prompt,row(1,'input_ids').flatten()) and all(row(i,'attention_mask').all() for i in (0,1))
    ids = torch.cat((prompt,torch.tensor(plaza[:91])))
    positions = torch.arange(len(ids))[None,:]
    tokens = (ids==config.audio_token_id)
    assert tokens.sum()==4500
    inp = weight('language_model.model.embed_tokens.weight')[ids][None,:,:].repeat(2,1,1)
    for i in (0,1):
        feats, mask = row(i,'input_features'), row(i,'stno_mask')
        embedding = []
        for a,b in zip(feats.split(1),mask.split(1),strict=True):
            h = encoder(a,stno_mask=b.to(encoder.dtype)).last_hidden_state
            embedding.append(projector(h.reshape(-1,config.audio_config.intermediate_size)))
        inp[i,tokens] = torch.cat(embedding).to(inp.dtype)
    del encoder,projector,embedding,h
    cfg = config.text_config
    cfg._attn_implementation = 'sdpa'
    pe = LlamaRotaryEmbedding(cfg)(inp,positions)
    checks = [0,45,46,47,48,57,58,68,69,79,80,90]
    indices = torch.tensor(checks)+len(prompt)-1
    attention = []
    for layer in range(cfg.num_hidden_layers):
        prefix = f'language_model.model.layers.{layer}.'
        with init_empty_weights():
            block = LlamaDecoderLayer(cfg,layer)
        block.load_state_dict({k[len(prefix):]:weight(k) for k in mapping if k.startswith(prefix)},strict=True,assign=True)
        block.eval()
        if layer==cfg.num_hidden_layers-1:
            x = block.input_layernorm(inp)
            def heads(proj):
                return proj(x).view(2,len(ids),-1,cfg.head_dim).transpose(1,2)
            q,k = apply_rotary_pos_emb(heads(block.self_attn.q_proj),heads(block.self_attn.k_proj),*pe)
            k = k.repeat_interleave(cfg.num_attention_heads//cfg.num_key_value_heads,dim=1)
            z = (q[:,:,indices].float() @ k.transpose(-1,-2).float()) * cfg.head_dim**-.5
            z.masked_fill_(torch.arange(len(ids))[None,:] > indices[:,None],-torch.inf)
            mass = z.softmax(-1).mean(1)
            attention = mass[:,:,tokens].sum(-1).tolist()
            del q,k,x,z,mass
        inp = block(inp,position_embeddings=pe,position_ids=positions,cache_position=positions[0])
        del block
    norm = LlamaRMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps)
    norm.load_state_dict({'weight':weight('language_model.model.norm.weight')},assign=True)
    logits = torch.nn.functional.linear(norm(inp[:,indices]),weight('language_model.lm_head.weight')).float()
    eos = json.loads((weights/'generation_config.json').read_text())['eos_token_id']
    result = {}
    for i,device in enumerate(('Meetup','Plaza')):
        rows = []
        for j,t in enumerate(checks):
            l = logits[i,j]
            target = plaza[t]
            rows.append(dict(next_index=t,native_plaza_token=target,argmax=int(l.argmax()),
                native_rank=1+int((l>l[target]).sum()), eos_rank=1+int((l>l[eos]).sum()),
                native_minus_eos=float(l[target]-l[eos]), final_layer_audio_attention=attention[i][j]))
        result[device] = rows
    (here/'dixtral-logits.json').write_text(json.dumps(dict(prefix='native Plaza text for both recordings',
        checkpoint='83d1ee5649097e4b6c0bd711080aa0cabadd96db',backend='CPU BF16 SDPA, teacher forced',
        eos=eos,results=result),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
