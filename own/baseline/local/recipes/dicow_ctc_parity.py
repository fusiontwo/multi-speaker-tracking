"""Check the release's dense CTC-state scatter against the selected-slot write."""
import argparse
import json
from pathlib import Path
import torch

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=root/'outputs/dicow-ctc-parity.json')
args=parser.parse_args()
results=[]
for dev in ['cpu','cuda'] if torch.cuda.is_available() else ['cpu']:
    torch.manual_seed(74)
    for active in ([True,True,True],[False,True,False],[False,False,False]):
        mask=torch.tensor(active,device=dev)
        states=torch.randn(3,113,19,2,device=dev)
        indices=torch.randn(3,113,device=dev).topk(8).indices
        updates=torch.randn(int(mask.sum()),19,2,8,device=dev)
        old=states.clone()
        old[mask]=old[mask].permute(0,2,3,1).scatter(3,indices[mask,None,None,:].repeat(1,19,2,1),updates).permute(0,3,1,2)
        new=states.clone()
        new[torch.where(mask)[0][:,None],indices[mask]]=updates.permute(0,3,1,2)
        assert torch.equal(old,new)
        results.append(dict(device=dev,active=active,compared=old.numel(),max_abs_diff=(new-old).abs().max().item()))
args.output.write_text(json.dumps(results,indent=2)+'\n')
