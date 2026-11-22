"""Supervised training using the unchanged author LibriCSS simulator and loss.

This does not invent missing clean speech, noise, RIRs, or validation WER.
Paper-profile selection requires an actual external session0 ASR evaluation.
Simulation-loss validation is available only as a separately named local run.
"""
from .runtime import ROOT, activate
activate()

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from data_loaders.libricss import LibriCSSDataset
from data_loaders.utils.collate_func import default_collate_func
from data_loaders.utils.my_distributed_sampler import MyDistributedSampler

from evaluation.io import digest
from .system import SpatialSystem, paper_config


def atomic_save(value, path):
    path = Path(path);tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, tmp);os.replace(tmp, path)


def rng_state():
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=[state[0], state[1].tolist(), *state[2:]],
        torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy'];np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])


def datasets(assets):
    required=['librispeech_dir', 'reverb_dir', 'rir_dir']
    missing=[name for name in required if not assets.get(name) or not Path(assets[name]).is_dir()]
    if missing:raise FileNotFoundError('Missing original training assets: '+', '.join(missing))
    speech=Path(assets['librispeech_dir'])
    for subset, held_out in [('train-clean-100',20), ('train-clean-360',50)]:
        speakers=[p for p in (speech/subset).iterdir() if p.is_dir()]
        if len(speakers)<=held_out:
            raise ValueError('Incomplete original training subset: '+subset)
    common=dict(libricss_dir=assets.get('libricss_dir','.'),
        librispeech_dir=assets['librispeech_dir'], reverb_dir=assets['reverb_dir'],
        rir_dir=assets['rir_dir'], target='direct_path',ovlp='hms',
        speech_overlap_ratio=[.1,1.],sir=[-5,5],snr=[5,20],audio_time_len=4.,
        sample_rate=16000,spk1_prob=1/3,spk2_prob=.8)
    # .8 is conditional on not choosing one speaker: 1/3, 8/15, 2/15
    # approximate the paper's 33%,53%,14%; the released .7 default differs.
    train=LibriCSSDataset(dataset='SimTrain',**common)
    dev=LibriCSSDataset(dataset='SimVal',**common)
    train_speakers={p.parent.parent.name for p in train.uttrs}
    dev_speakers={p.parent.parent.name for p in dev.uttrs}
    if train_speakers & dev_speakers:raise ValueError('Speaker leakage across source splits')
    if set(map(str,train.rirs)) & set(map(str,dev.rirs)):raise ValueError('RIR split leakage')
    for ds in [train,dev]:
        for path in ds.rirs:
            with np.load(path) as rir:
                if int(rir['fs'])!=16000 or not .2<=float(rir['RT60'])<=1.:
                    raise ValueError('RIR rate/T60 does not match paper: '+str(path))
                if rir['rir'].shape[0]<3 or rir['rir'].shape[1]!=7:
                    raise ValueError('Need three source positions and seven physical microphones')
    files=sorted({str(p) for ds in [train,dev] for p in [*ds.uttrs,*ds.rirs,*ds.noises]})
    audit=dict(train_source_files=len(train.uttrs),dev_source_files=len(dev.uttrs),
        train_speakers=len(train_speakers),dev_speakers=len(dev_speakers),
        files={p:digest(p) for p in files},mixture_arguments=common,
        epoch_mixtures=len(train), validation_mixtures=len(dev),
        differences=['source proportions use conditional .8 to match paper approximately; official class default is .7',
            'hms overlap placement and frequency normalization follow public code defaults; saved author task configuration unavailable'])
    return train,dev,audit


def train_batch(model, optimizer, mixture, targets, device):
    optimizer.zero_grad(set_to_none=True)
    loss, permutation=model.supervised_loss(mixture.to(device),targets.to(device))
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise FloatingPointError('Missing/nonfinite original-model gradient: '+name)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.detach()), gradient_norm_before_clip=float(norm),
        permutation=permutation.detach().cpu().tolist())


def checkpoint_average(paths, config):
    if len(paths)!=10 or len(set(map(str,paths)))!=10:
        raise ValueError('Exactly ten distinct consecutive checkpoints are required')
    average=None
    epochs=[]
    for path in paths:
        item=torch.load(path,map_location='cpu',weights_only=True)
        if item['config']!=config or item['kind']!='spatialnet_supervised_epoch':
            raise ValueError('Checkpoint architecture/training contract mismatch')
        epochs.append(item['epoch'])
        state=item['state_dict']
        if average is None:
            average={k:(v.double() if v.is_floating_point() else v.clone()) for k,v in state.items()}
        else:
            if set(average)!=set(state):raise ValueError('State keys differ')
            for key,value in state.items():
                if value.is_floating_point():average[key]+=value.double()
                elif not torch.equal(average[key],value):raise ValueError('Differing nonfloating state')
    if epochs!=list(range(epochs[0],epochs[0]+10)):
        raise ValueError('Paper averages trailing consecutive epochs, not ten best individual epochs')
    return {k:(v.div(10).to(state[k].dtype) if v.is_floating_point() else v) for k,v in average.items()}


def validation_wer(command, checkpoint_path, output):
    argv=[str(part).replace('{checkpoint}',str(checkpoint_path.resolve())).replace('{output}',str(output.resolve())) for part in command]
    if not argv or output.exists():raise ValueError('Fresh explicit validation command/output required')
    with output.with_suffix('.log').open('w') as log:
        subprocess.run(argv,cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)
    result=json.loads(output.read_text())
    from evaluation.validation_contract import require_session0_asr
    require_session0_asr(result)
    if result['checkpoint_sha256']!=digest(checkpoint_path) or result['split']!='dev':
        raise ValueError('Validation checkpoint/split mismatch')
    if result['dataset']!='libricss' or result['parent_sessions']!=['session0']:
        raise ValueError('Original selection is LibriCSS session0 only')
    if result['reference_words']<=0 or result['word_errors']<0:
        raise ValueError('Invalid WER counts')
    if not result.get('asr_provenance') or not result.get('predictions_sha256'):
        raise ValueError('ASR and prediction provenance required')
    return result['word_errors']/result['reference_words']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets',required=True);p.add_argument('--output',required=True)
    p.add_argument('--size',choices=['small','large'],default='small')
    p.add_argument('--epochs',type=int,required=True)
    p.add_argument('--profile',choices=['paper_recipe','local_simulation_validation'],required=True)
    p.add_argument('--validation-command',help='JSON array with {checkpoint} and {output} placeholders')
    p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--workers',type=int,default=0);p.add_argument('--checkpoint-layers',action='store_true')
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.epochs<10:raise ValueError('At least ten epochs needed for the paper averaging policy')
    if a.profile=='paper_recipe' and not a.validation_command:
        raise ValueError('Paper recipe requires actual original session0 ASR; simulated loss cannot replace WER')
    command=json.loads(Path(a.validation_command).read_text()) if a.validation_command else None
    assets=json.loads(Path(a.assets).read_text())
    train,dev,audit=datasets(assets)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=a.resume)
    config=paper_config(a.size,a.checkpoint_layers)
    sources={str(p):digest(p) for p in [Path(__file__),ROOT/'baselines/spatialnet/system.py',
        ROOT/'vendor/nbss/data_loaders/libricss.py',ROOT/'vendor/nbss/models/io/loss.py',
        ROOT/'vendor/nbss/models/arch/SpatialNet.py']}
    protocol=dict(config=config,source_hashes=sources,assets_sha256=digest(a.assets),
        profile=a.profile,epoch_budget=a.epochs,seed=a.seed,validation_command=command,
        validation='original_session0_WER' if command else 'supplemental_simulated_SA_SDR',
        batch_size=2,optimizer='Adam',learning_rate=.001,decay_per_epoch=.99,clip_norm=5.,
        epoch_budget_source='Explicit CLI budget; exact paper stopping epoch not published',
        original_paper_reproduction=False)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    model=SpatialSystem(config).to(a.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=.99)
    start_epoch=1;best_epoch=None;best_metric=float('inf');updates=0
    if a.resume:
        if json.loads((out/'protocol.json').read_text())!=protocol or json.loads((out/'asset_audit.json').read_text())!=audit:
            raise ValueError('Resume source/data/config changed')
        state=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state['state_dict'],strict=True);optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']);restore_rng(state['rng'])
        start_epoch=state['epoch']+1;best_epoch=state['best_epoch'];best_metric=state['best_metric'];updates=state['updates']
        trace_path=out/'training.jsonl'
        trace=[json.loads(line) for line in trace_path.read_text().splitlines()] if trace_path.exists() else []
        if [row['epoch'] for row in trace]==list(range(1,state['epoch'])):
            with trace_path.open('a') as stream:stream.write(json.dumps(state['last_row'])+'\n')
            trace.append(state['last_row'])
        if [row['epoch'] for row in trace]!=list(range(1,state['epoch']+1)):
            raise ValueError('Checkpoint/trace journal mismatch; retain evidence for inspection')
    else:
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        (out/'asset_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    sampler=MyDistributedSampler(train,seed=a.seed,shuffle=True)
    loader=DataLoader(train,batch_size=2,sampler=sampler,num_workers=a.workers,collate_fn=default_collate_func)
    dev_loader=DataLoader(dev,batch_size=2,sampler=MyDistributedSampler(dev,seed=a.seed+1,shuffle=False),
        num_workers=a.workers,collate_fn=default_collate_func)
    for epoch in range(start_epoch,a.epochs+1):
        begin=time.perf_counter();sampler.set_epoch(epoch-1);model.train();loss_sum=0.;batches=0
        for mixture,targets,_ in loader:
            row=train_batch(model,optimizer,mixture,targets[:,:,config['reference']],a.device)
            loss_sum+=row['loss'];batches+=1;updates+=1
        path=out/f'epoch_{epoch:03d}.pt'
        atomic_save(dict(kind='spatialnet_supervised_epoch',epoch=epoch,config=config,
            state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
            protocol_sha256=digest(out/'protocol.json'),original_paper_reproduction=False),path)
        if command:
            metric=validation_wer(command,path,out/f'validation_{epoch:03d}.json')
        else:
            model.eval();values=[]
            with torch.inference_mode():
                for mixture,targets,_ in dev_loader:
                    loss,_=model.supervised_loss(mixture.to(a.device),targets[:,:,config['reference']].to(a.device))
                    values.append(float(loss))
            metric=float(np.mean(values))
        if metric<best_metric:best_metric,best_epoch=metric,epoch
        row=dict(epoch=epoch,updates=updates,train_batches=batches,mean_training_loss=loss_sum/batches,
            learning_rate=optimizer.param_groups[0]['lr'],validation_metric=metric,
            best_epoch=best_epoch,seconds=time.perf_counter()-begin,checkpoint_sha256=digest(path))
        scheduler.step()
        atomic_save(dict(epoch=epoch,updates=updates,state_dict=model.state_dict(),optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),rng=rng_state(),best_epoch=best_epoch,best_metric=best_metric,
            last_row=row),out/'latest.pt')
        with (out/'training.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        keep=set(range(max(1,epoch-9),epoch+1))|set(range(max(1,best_epoch-9),best_epoch+1))
        for old in out.glob('epoch_*.pt'):
            if int(old.stem.split('_')[-1]) not in keep:old.unlink()
    if best_epoch<10:
        raise RuntimeError('Best epoch precedes ten saved epochs; paper edge case unspecified, no invented averaging')
    paths=[out/f'epoch_{e:03d}.pt' for e in range(best_epoch-9,best_epoch+1)]
    state=checkpoint_average(paths,config)
    atomic_save(dict(kind='spatialnet_averaged',config=config,state_dict=state,
        averaging='ten consecutive epochs ending at best validation epoch',
        checkpoint_hashes={str(p):digest(p) for p in paths},protocol_sha256=digest(out/'protocol.json'),
        original_paper_reproduction=False),out/'averaged.pt')
    (out/'completion.json').write_text(json.dumps(dict(status='completed_supervised_training_budget',
        epochs=a.epochs,updates=updates,best_epoch=best_epoch,profile=a.profile,
        checkpoint_sha256=digest(out/'averaged.pt'),original_paper_reproduction=False),indent=2)+'\n')


if __name__=='__main__':main()
