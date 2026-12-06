"""Verify that the real optimizer updated the live shared-layer paths at every commit."""
from pathlib import Path
import hashlib
import json
import torch

HERE=Path(__file__).resolve().parent
REV=json.loads((HERE/'g2.json').read_bytes())['base_revision']
RUN=HERE.parents[3]/'.artifacts/outputs/phasecoder-llm-20261202/gemma-runs'/REV

def inspect(path, step, initial=None):
    state=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    assert state['state']['global_step']==step and state['revision']==REV
    lora=state['lora']
    ids=state['opt']['param_groups'][0]['params']
    assert len(ids)==len(lora)+len(state['proj'])
    adam=state['opt']['state']
    param_ids=dict(zip(lora,ids[:len(lora)],strict=True))
    groups={}
    for part in ('q_proj','k_proj','v_proj','o_proj'):
        learned=moment=changed=0
        for i in range(20,35):
            name=f'layers.{i}.self_attn.{part}.lora_B.default.weight'
            learned+=int(bool(torch.count_nonzero(lora[name])))
            for matrix in ('lora_A','lora_B'):
                key=name.replace('lora_B',matrix)
                opt=adam.get(param_ids[key])
                if opt is not None:
                    assert opt['exp_avg'].shape==lora[key].shape
                    moment+=1
                if initial is not None:
                    changed+=int(not torch.equal(initial[key],lora[key]))
        groups[part]=dict(nonzero_B_of_15=learned,adam_states_of_30=moment,
                          changed_tensors_of_30=changed if initial is not None else None)
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(step=step,checkpoint_sha256=digest,groups=groups)

def main():
    torch.set_num_threads(1)
    old=RUN/'g3-cpu-bound-five-updates/committed-stages'
    new=RUN/'g3-cpu-shared-kv-five-updates/committed-stages'
    initial=torch.load(new/'step-0.pt',map_location='cpu',mmap=True,weights_only=False)['lora']
    historical=[inspect(old/f'step-{k}.pt',k) for k in range(2,6)]
    last=historical[-1]['groups']
    negative_endpoint=all(last[part]['nonzero_B_of_15']==0 for part in ('q_proj','o_proj'))
    first=json.loads((HERE.parent/'g2.json').read_bytes())['lora_gradient_norms']
    old_first={part:sum(bool(first[f'model.language_model.layers.{i}.self_attn.{part}.lora_B.default.weight'])
                        for i in range(20,35)) for part in ('q_proj','k_proj','v_proj','o_proj')}
    assert old_first['q_proj']==old_first['o_proj']==0 and old_first['v_proj']==15
    verified=[]
    for k in range(1,6):
        path=new/f'step-{k}.pt'
        if k==5 and not path.is_file() and (HERE/'g3-training.json').is_file():
            path=Path(json.loads((HERE/'g3-training.json').read_bytes())['checkpoint'])
        if not path.is_file():
            continue
        row=inspect(path,k,initial)
        for part in ('q_proj','o_proj'):
            group=row['groups'][part]
            assert group['nonzero_B_of_15']==15 and group['adam_states_of_30']==30
        for part in ('k_proj','v_proj'):
            assert not any(row['groups'][part].values())
        verified.append(row)
    tmp=HERE/'optimizer-paths.pending'
    tmp.write_text(json.dumps(dict(historical_endpoint_negative_control_passed=negative_endpoint,
                                   historical_first_backward_nonzero_B_gradients=old_first,
                                   historical_commits=historical,corrected=verified),indent=1)+'\n')
    tmp.replace(HERE/'optimizer-paths.json')

if __name__=='__main__':
    main()
