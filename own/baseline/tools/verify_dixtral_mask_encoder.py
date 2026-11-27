"""Trace the first audio transformation affected by two versions of the official Dixtral oracle mask."""
import argparse
import hashlib
import json
import torch
import yaml
from lhotse import CutSet
from safetensors import safe_open
from transformers import AutoProcessor

from verify_dixtral_mask_history import LhotseLongFormDataset, base, datasets, read, root, sha, sources
from data.collators import DataCollator, _assemble_stno_mask
from models.dixtral.configuration_dixtral import DixtralConfig
from models.dixtral.modeling_dixtral import DixtralEncoder


class InitialStageComplete(Exception):
    pass


def digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def probe(key):
    protocol,old_method,origin=sources()
    mdl=root/'models/dixtral'
    pilot=read(base/'evidence/inputs'/f'dixtral-{key}-mask-history-pilot.json')
    split=root/'data/manifests'/protocol['table_3'][datasets[key]]['manifest']
    assert sha(split)==pilot['manifest_sha256']
    cuts=CutSet.from_file(split).to_eager()
    proc=AutoProcessor.from_pretrained(mdl,local_files_only=True)
    dataset=LhotseLongFormDataset(cutset=cuts,feature_extractor=proc.feature_extractor)
    profile=root/'outputs'/f'dixtral-asr-{key}-primary/group-00000/attempt-001'
    if not (profile/'completed.json').is_file():
        profile,=list(profile.parent.glob('attempt-*/completed.json'))
        profile=profile.parent
    cfg=yaml.safe_load((profile/'hydra/.hydra/config.yaml').read_bytes())
    assert cfg['training']['per_device_eval_batch_size']==2 and cfg['training']['predict_with_generate']
    collate=DataCollator(processor=proc,model_id=cfg['model']['dixtral_base_model'],
        max_length=cfg['training']['generation_max_length'],num_soft_prompts=cfg['model']['num_soft_prompts'],
        prep_for_generate=True)
    samples=[dataset[i] for i in range(2)]
    batch=collate(samples)
    old_inputs=[]
    for sample in samples:
        uid,speaker=sample['idx'].rsplit(',',1)
        historical=torch.from_numpy(old_method(dataset,cuts[uid],speaker))
        old_inputs.append({'stno_mask':historical})
    new=batch['stno_mask']
    old=_assemble_stno_mask(old_inputs).to(new.dtype)
    different=torch.any(old!=new,dim=1)
    # Examine the first actual 30 s encoder block, in official loader order.
    current,previous=new[:1],old[:1]
    assert different[0].any() and torch.equal(new,_assemble_stno_mask(samples).to(new.dtype))
    spec=DixtralConfig.from_pretrained(mdl).audio_config
    assert spec.use_fddt and spec.use_dicow_encoder and spec.use_pre_pos_fddt
    with torch.device('meta'):
        tower=DixtralEncoder(spec)
    index=read(mdl/'model.safetensors.index.json')['weight_map']
    loaded={}
    for attr in ['conv1','conv2','initial_fddt']:
        mod=getattr(tower,attr); state={}
        for name in mod.state_dict():
            path='audio_tower.'+attr+'.'+name
            shard=mdl/index[path]
            with safe_open(shard,framework='pt',device='cpu') as s:
                state[name]=s.get_tensor(path)
            loaded[path]=dict(dtype=str(state[name].dtype),sha256=digest(state[name]))
        mod.load_state_dict(state,strict=True,assign=True)
    tower.eval()
    features=batch['input_features'][:1]
    traces=[]
    def observe(module,args,out):
        traces.append((args[0].detach().clone(),out.detach().clone()))
        raise InitialStageComplete
    with tower.initial_fddt.register_forward_hook(observe),torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
        for mask in (current,previous):
            try:
                tower(input_features=features,stno_mask=mask)
            except InitialStageComplete:
                pass
    (x,now),(y,before)=traces
    assert torch.equal(x,y) and now.shape==before.shape==(1,1500,spec.hidden_size)
    changed=(now!=before)[0]
    assert torch.equal(changed.any(-1),different[0]) and changed.any()
    report=dict(versions=origin['source'],checkpoint=origin['model_revision'],parameters=loaded,
        execution=dict(device='cpu',autocast='bfloat16',torch=torch.__version__,threads=torch.get_num_threads()),
        source_raw_run=str(profile.relative_to(root)),source_receipt_sha256=sha(profile/'completed.json'),
        original_manifest_sha256=sha(split),samples=[s['idx'] for s in samples],
        acoustic_features_sha256=digest(features),convolution_sha256=digest(x),
        current_mask_sha256=digest(current),historical_mask_sha256=digest(previous),
        current_output_sha256=digest(now),historical_output_sha256=digest(before),
        different_frames=int(changed.any(-1).sum()),changed_values=int(changed.sum()),
        total_values=changed.numel(),max_abs_difference=(now.float()-before.float()).abs().max().item(),
        scope='First native two-speaker inference batch, first 30-second input block, CPU BF16 first FDDT only.')
    path=base/'evidence/inputs'/f'dixtral-{key}-mask-encoder.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(key,report['different_frames'],report['changed_values'],report['max_abs_difference'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=('ami-sdm','lsmix-1'))
    torch.set_num_threads(1)
    probe(parser.parse_args().dataset)
