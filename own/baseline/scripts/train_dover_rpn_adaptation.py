"""Restore the native telephone RPNSD and adapt it on frozen AMI training-only force alignments."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

from common.file_hash import sha256_file
from scripts.dover_rpn_operators import install


def bind_author_code(rpnsd, faster, work):
    sys.path.insert(0,str((rpnsd/"scripts").resolve()))
    install(faster,work/"operators")
    target_path = rpnsd/"scripts/model/rpn/proposal_target_layer_cascade.py"
    target_name = "model.rpn.proposal_target_layer_cascade"
    target_code = target_path.read_text()
    old = ".index((offset.view(-1),))"
    if target_code.count(old) != 1:
        raise ValueError("Unexpected RPNSD proposal-to-speaker indexing")
    spec = importlib.util.spec_from_file_location(target_name, target_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[target_name] = module
    # Tensor.index((indices,)) was removed. Its single 1-D coordinate indexes
    # the flattened speaker-label array along dimension zero.
    exec(compile(target_code.replace(old, "[offset.view(-1)]"), str(target_path), "exec"), module.__dict__)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("rpnsd","faster","weights","data","evidence","work"):
        p.add_argument(arg,type=Path)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--steps",type=int,required=True)
    p.add_argument("--updates-per-run", type=int, help="Write a resumable checkpoint after this many updates.")
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    a=p.parse_args()
    if a.steps<1 or a.batch<1:
        raise ValueError("Use a positive number of batches and steps")
    a.work.mkdir(parents=True,exist_ok=True)
    bind_author_code(a.rpnsd,a.faster,a.work)
    from model.faster_rcnn.resnet import resnet
    from model.utils.config import cfg, _merge_a_into_b, edict
    from diarization_dataset import DiarDataset

    verified=json.loads((a.evidence/"chunk_verification.json").read_text())
    labels=json.loads((a.evidence/"forced_words.json").read_text())
    if verified["source_proof"]!=sha256_file(a.evidence/"forced_words.json") or verified["wav_scp_sha256"]!=sha256_file(a.data/"wav.scp"):
        raise ValueError("Not the verified source corpus")
    ids_sha=sha256_file(a.evidence/"chunks.jsonl")
    if ids_sha!=verified["manifest_sha256"]:
        raise ValueError("Different window roster")
    weights_sha=sha256_file(a.weights)
    if weights_sha!="568522bb9663f86a847516e5bcf3f133b63f236bedac6bd0edea690f1c849dc4":
        raise ValueError("Not the RPNSD release checkpoint")
    seed=7
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    config_path=a.rpnsd/"cfgs/res101.yml"
    _merge_a_into_b(edict(yaml.safe_load(config_path.read_text())),cfg)
    if cfg.POOLING_MODE!="align":
        raise ValueError("Unsupported native proposal pooling")
    model=resnet(labels["speakers"]+1,101,pretrained=None,freeze=False,set_bn_fix=False)
    model.create_architecture()
    original=torch.load(a.weights,map_location="cpu",weights_only=True)["model"]
    current=model.state_dict()
    skipped=[k for k in original if k not in current or current[k].shape!=original[k].shape]
    if {k for k in skipped} != {"RCNN_cls_score.weight","RCNN_cls_score.bias"}:
        raise ValueError(f"Unexpected incompatible RPN weights {skipped}")
    current.update({k:v for k,v in original.items() if k not in skipped})
    model.load_state_dict(current,strict=True)
    source_tensor_count = len(original)
    missing = sorted(set(current).difference(original))
    if any(not k.endswith("num_batches_tracked") for k in missing):
        raise ValueError(f"Missing pretrained backbone parameters: {missing}")
    del original,current
    model.to(a.device).train()
    groups=[]
    for name,param in model.named_parameters():
        if param.requires_grad:
            bias="bias" in name
            groups.append(dict(params=[param],lr=4e-5*(cfg.TRAIN.DOUBLE_BIAS+1 if bias else 1),
                               weight_decay=cfg.TRAIN.WEIGHT_DECAY if not bias or cfg.TRAIN.BIAS_DECAY else 0))
    optimizer=torch.optim.SGD(groups,momentum=0.9)
    dataset=DiarDataset(str(a.data),8000,512,80,None,20,0.,0.2)
    rows={r["id"]:r for r in map(json.loads,(a.evidence/"chunks.jsonl").open())}
    if set(dataset.uttlist)!=rows.keys():
        raise ValueError("Native data loader changed the training split")
    ck = a.work/"adapted.pth"
    policy = dict(batch=a.batch,seed=seed,source=weights_sha,inputs=ids_sha,config=sha256_file(config_path),device=a.device)
    start = 0
    if ck.exists():
        saved = torch.load(ck,map_location="cpu",weights_only=True)
        if saved.get("policy") != policy:
            raise ValueError("Existing checkpoint belongs to a different training protocol")
        model.load_state_dict(saved["model"],strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if a.device=="cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        algorithm,keys,pos,has_gauss,cached=saved["numpy_rng"]
        np.random.set_state((algorithm,keys.numpy().astype(np.uint32),pos,has_gauss,cached))
        start=saved["steps"]
        del saved
    stop = a.steps if a.updates_per_run is None else min(a.steps, start+a.updates_per_run)
    steps_per_epoch = math.ceil(len(dataset)/a.batch)
    if stop <= start:
        if start==a.steps:
            return
        raise ValueError("No new training steps requested")
    progress=[]
    def tensor_digest(t):
        return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    watched=model.RCNN_rpn.RPN_cls_score.weight
    initial_digest=tensor_digest(watched)
    current_epoch=None
    for i in range(start,stop):
        epoch, batch_index = divmod(i,steps_per_epoch)
        if epoch!=current_epoch:
            order=torch.randperm(len(dataset),generator=torch.Generator().manual_seed(seed+epoch)).tolist()
            current_epoch=epoch
        batch=[]
        for idx in order[batch_index*a.batch:(batch_index+1)*a.batch]:
            sid=dataset.uttlist[idx]
            if sha256_file(a.data/"wav"/(sid+".wav"))!=rows[sid]["wav_sha256"] or sha256_file(a.data/"label"/(sid+".rttm"))!=rows[sid]["labels_sha256"]:
                raise ValueError(f"Modified training window {sid}")
            batch.append(dataset[idx])
        names,feature,target,counts=torch.utils.data.default_collate(batch)
        optimizer.zero_grad()
        output=model(feature.to(a.device).float(),target.to(a.device).float(),counts.to(a.device),"train")
        losses=[v.mean() for v in output[3:8]]
        loss=losses[0]+losses[1]+losses[2]+0.1*losses[3]+losses[4]
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite RPNSD native objective on {names}")
        loss.backward()
        if watched.grad is None or not torch.isfinite(watched.grad).all() or not watched.grad.norm()>0:
            raise ValueError("Missing native region-proposal gradient")
        optimizer.step()
        row=dict(step=i+1,source_ids=list(names),labels=counts.tolist(),feature_shape=list(feature.shape),
                 native_loss_terms=[v.item() for v in losses],total=loss.item(),rpn_gradient_norm=watched.grad.norm().item())
        print(row,flush=True)
        progress.append(row)
    changed=tensor_digest(watched)
    if changed==initial_digest:
        raise ValueError("Region-proposal parameters did not change")
    tmp=a.work/"adapted.tmp"
    name,keys,pos,has_gauss,cached=np.random.get_state()
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),steps=stop,policy=policy,
                    numpy_rng=(name,torch.from_numpy(keys.astype(np.int64)),pos,has_gauss,cached),
                    python_rng=random.getstate(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if a.device=="cuda" else None),tmp)
    tmp.replace(ck)
    result=dict(training_steps=stop,start_step=start,target_steps=a.steps,steps_per_epoch=steps_per_epoch,batch=a.batch,device=a.device,seed=seed,source_sha256=weights_sha,
                inputs_sha256=ids_sha,cfg_sha256=sha256_file(config_path),source_tensors=source_tensor_count,loaded_source_tensors=source_tensor_count-len(skipped),
                newly_initialized_bn_counters=missing,
                adapted_speaker_head=skipped,initial_rpn_sha256=initial_digest,updated_rpn_sha256=changed,
                checkpoint_sha256=sha256_file(ck),observations=progress,
                scope="Local AMI adaptation on the original forced word timings. The authors' final checkpoint, annotation transformation and AMI schedule are unverified.")
    serialized=json.dumps(result,indent=2)+"\n"
    (a.work/f"updates_{start}_{stop}.json").write_text(serialized)
    temp_log=a.work/"training.tmp"
    temp_log.write_text(serialized)
    temp_log.replace(a.work/"training.json")


if __name__=="__main__":
    main()
