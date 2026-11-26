"""Compare scores and CTC states from both TS-ASR implementations on identical candidate prefixes."""
import hashlib
import importlib.util
import json
from pathlib import Path

import torch

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
paths=[root/'src'/directory/'src/models/dicow/decoding.py' for directory in ('ts-asr','ts-asr-compact-ctc')]


def module(path):
    spec=importlib.util.spec_from_file_location(path.parent.parent.parent.parent.name.replace('-','_'),path)
    implementation=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    return implementation.CTCPrefixScore


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def compare(first,second):
    assert first.shape==second.shape and first.dtype==second.dtype and torch.equal(first,second)
    return dict(shape=list(first.shape),sha256=digest(first))


def run(device):
    torch.manual_seed(20261126)
    x=torch.randn(6,17,1009,device=device).log_softmax(-1)
    scorers=[module(path)(x,1008,1007) for path in paths]
    assert scorers[1].r is None and not hasattr(scorers[1],'xs')
    baseline_bytes=sum(t.untyped_storage().nbytes() for t in (scorers[0].r,scorers[0].xs))
    initial=[s.initial_state() for s in scorers]
    state=compare(initial[0][0],initial[1][0])
    initial_scores=compare(initial[0][1],initial[1][1])
    records=[]
    for active,candidate_count in (([0,1,2,3,4,5],500),([0,2,3,5],500),([1,3],37),([],37)):
        mask=torch.zeros(6,device=device,dtype=torch.bool)
        mask[active]=True
        ids=torch.rand((6,1007),device=device).topk(candidate_count-2).indices[mask]
        sentinel=torch.tensor([1007,1008],device=device).expand(len(active),2)
        candidates=torch.cat((ids,sentinel),dim=1)
        prefixes=torch.ones((len(active),3),device=device,dtype=torch.long)
        if active:
            prefixes[:,-1]=candidates[:,0]
        decoded=torch.arange(len(active),device=device)%4
        if not active:
            errors=[]
            for i,scorer in enumerate(scorers):
                try:
                    scorer(prefixes,candidates,decoded,mask,initial[i][0][mask])
                except RuntimeError as err:
                    errors.append(str(err))
            assert len(errors)==2 and errors[0]==errors[1] and 'min()' in errors[0]
            records.append(dict(active=active,candidates=candidate_count,upstream_empty_input_error=errors[0]))
            continue
        result=[s(prefixes,candidates,decoded,mask,initial[i][0][mask]) for i,s in enumerate(scorers)]
        scores=compare(result[0][0],result[1][0])
        states=compare(result[0][1],result[1][1])
        records.append(dict(active=active,candidates=candidate_count,scores=scores,states=states,
                            old_state_storage_bytes=result[0][1].untyped_storage().nbytes(),
                            new_state_storage_bytes=result[1][1].untyped_storage().nbytes()))
    return dict(initial_state=state,initial_scores=initial_scores,before_constructor_workspace_bytes=baseline_bytes,
                after_constructor_workspace_bytes=0,cases=records)


if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(0.035)
    data=dict(source_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
              patch_sha256=hashlib.sha256((base/'patches/dicow-ctc-prefix-workspace.patch').read_bytes()).hexdigest(),
              cpu=run('cpu'),cuda=run('cuda'))
    dest=base/'evidence/inputs/dicow-ctc-prefix-states.json'
    dest.write_text(json.dumps(data,indent=2)+'\n')
    print('Equal scores and states in six CPU/CUDA cases. Both implementations report the same empty-input error.')
