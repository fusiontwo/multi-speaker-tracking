"""Preserve and verify the first full-source SpatialNet Small update for immediate evaluation."""
import json
import shutil
from pathlib import Path
import torch
from baselines.spatialnet.train_streaming import datasets,MyDistributedSampler,default_collate_func
from baselines.spatialnet.system import SpatialSystem
from baselines.spatialnet.training import restore_rng,train_batch,atomic_save
from evaluation.io import digest,read_jsonl

RUN=Path('results/metrics/spatialnet_full_source_local')
OUT=Path('results/metrics/spatialnet_verified_first_update')


def main():
    OUT.mkdir(exist_ok=True)
    config=Path('configs/spatialnet_local_original.json')
    settings=json.loads((RUN/'protocol.json').read_text())
    checkpoint=OUT/'initial.pt'
    if not checkpoint.exists():
        candidate=RUN/'latest.pt'
        if torch.load(candidate,map_location='cpu',weights_only=True)['updates']!=0:raise ValueError('Original untrained state unavailable')
        shutil.copyfile(candidate,checkpoint)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if digest(config)!=settings['assets_sha256'] or state['updates']!=0 or state['protocol_sha256']!=digest(RUN/'protocol.json'):
        raise ValueError('This first-step audit requires the original initial state and source manifest')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    train,_,_=datasets(json.loads(config.read_text()))
    sampler=MyDistributedSampler(train,seed=settings['seed'],shuffle=True)
    sampler.set_epoch(0);items=list(iter(sampler))[:2]
    selected=[i for _,s in items for i in train.uttrs.selected_indices(s)]
    train.uttrs.prepare(selected)
    for i in set(selected):train.uttrs.fetch(i)
    model=SpatialSystem(settings['config']).cuda().train()
    model.load_state_dict(state['state_dict'],strict=True)
    opt=torch.optim.Adam(model.parameters(),lr=.001);opt.load_state_dict(state['optimizer']);restore_rng(state['rng'])
    x,y,meta=default_collate_func([train[item] for item in items])
    result=train_batch(model,opt,x,y[:,:,settings['config']['reference']],'cuda')
    evidence=[r['last_batch'] for r in read_jsonl(RUN/'progress.jsonl') if r['update']==1]
    if not evidence or any(abs(r[k]-result[k])>1e-5 for r in evidence for k in ('loss','gradient_norm_before_clip')):
        raise ValueError('Independent first-step replay differed from original loss or gradients')
    if any(r['permutation']!=result['permutation'] for r in evidence):raise ValueError('Different PIT supervision')
    target=OUT/'trained.pt'
    atomic_save(dict(kind='spatialnet_full_source_partial_update',updates=1,config=settings['config'],state_dict=model.state_dict(),
        source_protocol=digest(RUN/'protocol.json'),initialized_from=digest(checkpoint)),target)
    d=dict(updates=1,matched_previous_attempts=len(evidence),optimizer_result=result,items=[[int(i),int(s)] for i,s in items],
        template_sha256=digest(checkpoint),model_sha256=digest(target),protocol_sha256=digest(RUN/'protocol.json'),
        native_training_sha256=digest('baselines/spatialnet/train_streaming.py'),script_sha256=digest(__file__),
        scope='Independent capture of the native first full-source update for a transferable diagnostic. The corpus, sampler, objective and architecture match the original local long run. The optimizer loss, assignment and gradient norm agree with its first logged update. This initial weight state does not represent convergence.')
    (OUT/'completion.json').write_text(json.dumps(d,indent=2)+'\n');print(result,flush=True)


if __name__=='__main__':main()
