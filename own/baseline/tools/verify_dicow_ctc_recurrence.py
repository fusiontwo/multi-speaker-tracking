"""Compare every CUDA frame/candidate CTC state with the released PyTorch calculations."""
import hashlib
import json
from pathlib import Path
import sys
import time
import torch

from verify_dicow_prefix_workspace import module, paths
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'recipes'))
from dicow_ctc_recurrence import forward


def sha(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


def control(dtype,b,t,k,lengths):
    generator=torch.Generator(device='cuda').manual_seed(125921+b+t+k)
    logits=torch.randn((b,t,k+1),generator=generator,device='cuda',dtype=dtype).log_softmax(-1)
    prefix=module(paths[1])(logits,k,k-1)
    prefix.xs=logits[:,:,:k].contiguous()
    phi=torch.randn((b,t,k),device='cuda',generator=generator).log_softmax(-1)
    start=torch.tensor(lengths,device='cuda',dtype=torch.long)
    state=torch.full((b,t,2,k),-1e10,device='cuda')
    state[start==0,0,0,:]=prefix.xs[start==0,0,:].float()
    prefix.r=state.clone()
    torch.cuda.synchronize()
    before=time.monotonic()
    prefix._compute_log_psi(start,phi,logits)
    torch.cuda.synchronize()
    reference_seconds=time.monotonic()-before
    candidate=state.clone()
    forward(candidate,phi,prefix.xs,logits[:,:,k],start.clamp(min=1))
    torch.cuda.synchronize()
    use=state.clone()
    before=time.monotonic()
    forward(use,phi,prefix.xs,logits[:,:,k],start.clamp(min=1))
    torch.cuda.synchronize()
    elapsed=time.monotonic()-before
    assert torch.equal(candidate,use)
    delta=(candidate-prefix.r).abs()
    data=dict(shape=list(candidate.shape),emission_dtype=str(dtype),lengths=lengths,
              different=int(torch.count_nonzero(delta)),maximum=float(delta.max()),official_state_sha256=sha(prefix.r),
              candidate_state_sha256=sha(candidate),official_wall_seconds=reference_seconds,candidate_warm_wall_seconds=elapsed)
    print(data,flush=True)
    return data


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.025)
    torch.manual_seed(5192)
    cases=[(torch.float32,2,17,5,[0,3]),(torch.float32,3,41,39,[4,8,17]),
           (torch.bfloat16,2,83,129,[0,0]),(torch.float32,5,188,500,[0,41,22,8,6])]
    rows=[control(*case) for case in cases]
    result=dict(source_sha256=hashlib.sha256(paths[1].read_bytes()).hexdigest(),
                implementation_sha256=hashlib.sha256((base/'recipes/dicow_ctc_recurrence.py').read_bytes()).hexdigest(),
                torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),cases=rows)
    dest=base/'evidence/inputs/dicow-ctc-recurrence-control.json'
    dest.write_text(json.dumps(result,indent=2)+'\n')
    assert all(row['different']==0 for row in rows)
