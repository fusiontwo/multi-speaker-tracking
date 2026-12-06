"""Inspect BF16 checkpoint bit patterns without loading the whole 15 GB backbone."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
MODEL=HERE.parents[3]/'.artifacts/outputs/phasecoder-llm-20261202/model'
snap,=MODEL.glob('gemma-3n-E4B-it@*')
index=json.loads((snap/'model.safetensors.index.json').read_bytes())['weight_map']
cfg=json.loads((snap/'config.json').read_bytes())['text_config']
old=json.loads((HERE.parent/'g2.json').read_bytes())['lora_gradient_norms']

def tensor(k):
    path=snap/index[k]
    with path.open('rb') as f:
        size=int.from_bytes(f.read(8),'little')
        h=json.loads(f.read(size))[k]
    assert h['dtype']=='BF16'
    start,stop=h['data_offsets']
    return np.memmap(path,dtype='<u2',offset=8+size+start,mode='r',shape=tuple(h['shape']))

def main():
    first=cfg['num_hidden_layers']-cfg['num_kv_shared_layers']
    types=cfg['layer_types']
    rows=[]
    for i in range(len(types)):
        row={'layer':i,'type':types[i],'donor':max(j for j in range(first) if types[j]==types[i]) if i>=first else None}
        for name in ('q_proj','k_proj','v_proj','o_proj'):
            key=f'model.language_model.layers.{i}.self_attn.{name}'
            w=tensor(key+'.weight')
            row[name]={'shape':w.shape,'nonzero':int(np.count_nonzero(w & 0x7fff)),
                       'bf16_bytes_sha256':hashlib.sha256(w).hexdigest(),'g2_lora_b_norm':old[key+'.lora_B.default.weight']}
        rows.append(row)
    dest=HERE/'inventory.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(dict(revision=snap.name.split('@')[1],rows=rows),indent=1)+'\n')
    tmp.replace(dest)
    print([(r['layer'],r['donor'],r['k_proj']['nonzero'],r['v_proj']['nonzero']) for r in rows[first-3:]])
if __name__=='__main__':
    main()
