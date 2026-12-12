"""Compare all original Gate 3 training inputs to the single-target-only patched renderer."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import training_route
sys.path.insert(0,str(HERE.parent))
from paired_cpu import c
from gates import collate

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    tree=training_route.prepare()
    spec=importlib.util.spec_from_file_location('single_target_radial_gate',tree/training_route.DATA)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg=c.read(c.CFG)
    sampler=module.LibriSpeechTSEDataset(**cfg['train_data'],random_seed=230,return_source_components=True)
    sampler.set_epoch(0)
    original=training_route.OUT/'bounded-epoch-2/historical-inputs.json'
    rows=c.read(original)['rows']
    assert [r['i'] for r in rows]==list(range(16))
    for i,reference in enumerate(rows):
        rendered=c.render(sampler,i)
        assert {'i':i,**c.record(rendered)}==reference
        item=sampler[i]
        expected=collate([item])
        isolated=module.array_agnostic_collate_fn([{k:v for k,v in item.items() if k not in ('source_components','source_directions')}])
        for k,v in expected.items():
            if isinstance(v,torch.Tensor):
                assert torch.equal(v,isolated[k])
        assert not module.model_auxiliary_kwargs(isolated,torch.device('cpu')).get('enrolled_activity_target')
    reg=c.CFG.parent.parent/'gates/gate3_hold3.json'
    result=c.read(reg)
    assert result['curve'][-1]['switch']['frac_closer_to_int1_than_target']==2/16
    hashes={}
    for name in ['network_TACDeFTAN2.py','train.py']:
        part=Path('src/training')/name
        assert digest(tree/part)==digest(training_route.UPSTREAM/part)
        hashes[name]=digest(tree/part)
    receipt=dict(n=16,switched_success_on_original_inputs=2,all_sample_bindings_equal=True,
        historical_gate_result_sha256=digest(reg),original_roster_sha256=digest(original),
        corrected_dataset_sha256=digest(tree/training_route.DATA),official=hashes,fields=list(rows[0]),
        applicability='single-target Gate 3 seed-230 epoch-zero inputs')
    c.dump(HERE/'native-tiny-input-identity.json',receipt)

if __name__=='__main__':
    main()
