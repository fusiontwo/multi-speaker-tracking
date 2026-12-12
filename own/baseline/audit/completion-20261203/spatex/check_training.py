"""Check the completed isolated FP32 model, optimizer and exact retry prefix in a second installation."""
from pathlib import Path
import hashlib
import json
import math
import sys
import torch

folder=Path(__file__).resolve().parent/sys.argv[1]
prior=folder.parents[2]/'spatex-full-pair-training/inputs/hold3.pt'
info=json.loads((folder/'trained.json').read_bytes())
rows=json.loads((folder/'updates.json').read_bytes())
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
assert digest(folder/'endpoint.pt')==info['sha256']
def load(p):
    return torch.load(p,map_location='cpu',weights_only=False)
end=load(folder/'endpoint.pt')
resume=load(folder/'resume.pt')
parent=load(prior)
assert resume['fingerprint']==info['fingerprint'] and resume['arm']==folder.name
assert resume['rows']==rows and resume['next_presentation']==24
assert len(rows)==12 and [x['step'] for x in rows]==list(range(2841,2853))
earlier=folder/'superseded-uncheckpointed-updates.json'
old=json.loads(earlier.read_bytes()) if earlier.is_file() else []
assert rows[:len(old)]==old
assert torch.equal(torch.Generator().set_state(resume['rng']).get_state(),resume['rng'])
weights=end['model_state_dict']
assert weights.keys()==parent['model_state_dict'].keys()==resume['model'].keys()
groups={}
for name,x in weights.items():
    assert torch.equal(x,resume['model'][name]) and torch.isfinite(x).all()
    if x.is_floating_point():
        group=name.split('.',1)[0]
        diff=(x.double()-parent['model_state_dict'][name].double()).square().sum().item()
        groups[group]=groups.get(group,0)+diff
eo,ro=end['optim_state_dict'],resume['optimizer']
assert eo['param_groups']==ro['param_groups'] and eo['state'].keys()==ro['state'].keys()
for key,states in eo['state'].items():
    assert states.keys()==ro['state'][key].keys()
    assert int(states['step'])==2852
    for name,value in states.items():
        assert torch.equal(value,ro['state'][key][name]) and torch.isfinite(value).all()
assert groups['azim_embedding']>0 and all(r['directional_microbatch_grad_l2']>0 for r in rows)
result=dict(arm=folder.name,endpoint_sha256=info['sha256'],parent_sha256=digest(prior),
    resume_sha256=digest(folder/'resume.pt'),compared_updates=len(rows),original_retry_prefix_bitwise_records=len(old),
    all_adam_steps=2852,consumed_presentations=24,delta_l2_by_module={k:math.sqrt(x) for k,x in groups.items()},
    finite=True,software=torch.__version__)
(folder/'training-verified.json').write_text(json.dumps(result,indent=2)+'\n')
print(folder.name,len(old),result['delta_l2_by_module']['azim_embedding'])
