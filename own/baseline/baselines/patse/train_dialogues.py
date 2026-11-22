"""Stream complete paper-sized reconstructed PATSE dialogues through the supervised network."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import signal
import tempfile
import time

import numpy as np
import torch
from .model import pretrained_backbone_model
from .simulated_dialogues import CONFIG,ROOT,render
from .training import atomic_save,configure,objective,train_batch,rng_state,restore_rng,source_hashes
from evaluation.io import read_jsonl,digest


def windows(scene,mix,targets,masks):
    for i,s in enumerate(scene['speakers']):
        unit=np.array(s['xyz'])-scene['center']
        unit/=np.linalg.norm(unit)
        geometry=dict(microphones_m=torch.tensor(scene['microphones'],dtype=torch.float32)[None],
                      source_direction=torch.tensor(unit,dtype=torch.float32)[None],sound_speed_m_s=torch.tensor([343.]))
        for start in range(0,mix.shape[1]-64000+1,32000):
            sl=slice(start,start+64000)
            if masks[i][sl].all() or not masks[i][sl].any():continue
            yield dict(mixture=torch.from_numpy(mix[:,sl])[None],reference=torch.from_numpy(targets[i,sl])[None],
                       silent_mask=torch.from_numpy(masks[i][sl])[None],**geometry)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--epochs',type=int,required=True)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.epochs<1:raise ValueError('Declare at least one complete corpus pass')
    configure(a.seed)
    folder=Path(a.output);folder.mkdir(exist_ok=a.resume,parents=True)
    cfg=json.loads(CONFIG.read_text())
    plan=read_jsonl(ROOT/'scenes.jsonl')
    rec=json.loads((ROOT/'plan.json').read_text())
    if digest(ROOT/'scenes.jsonl')!=rec['plan_sha256'] or len(plan)!=3360:raise ValueError('Complete plan required')
    train=[s for s in plan if s['split']=='train']
    dev=[s for s in plan if s['split']=='dev']
    def groups(rows,spk):
        return {e['speaker'] for s in rows for e in s['speakers']} if spk else {s['noise']['git_blob'] for s in rows}
    if len(train)!=3000 or len(dev)!=360 or any(groups(train,b)&groups(dev,b) for b in [True,False]):
        raise ValueError('Split sizes or source exclusivity violated')
    if (groups(train,True)|groups(dev,True))&set(rec['excluded_replay_speakers']):
        raise ValueError('Named LibriReplay test speaker in training')
    model,backbone=pretrained_backbone_model(device='cuda')
    optimizer=torch.optim.Adam(model.parameters(),lr=5e-4)
    protocol=json.loads(json.dumps(dict(seed=a.seed,epochs=a.epochs,manifest=rec,source_sha256=source_hashes(),
        model=model.configuration(),backbone=backbone,learning_rate=5e-4,alpha=.005,batch_size=1,clip_norm=5.,epsilon=1e-8,
        window='4 s / 2 s hop. Each room and each eligible mixed-state target window visited once per pass. Ordered windows shuffled per training room; development order fixed.',
        optimizer='Adam; no LR schedule',checkpoint='Minimum development loss across declared full passes',original_paper_reproduction=False,
        aggregation='Average the per-example published loss over eligible windows; original empty-region handling and epoch budget unpublished.')))
    path=folder/'protocol.json'
    if a.resume:
        if json.loads(path.read_text())!=protocol:raise ValueError('Training resume configuration changed')
        saved=torch.load(folder/'latest.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(saved['state_dict'],strict=True);optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'])
        done=saved['rooms'];best=saved['best_dev_loss']
    else:
        path.write_text(json.dumps(protocol,indent=2)+'\n');done=[];best=float('inf')
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    completed=finished_keys(done)
    for epoch in range(1,a.epochs+1):
        order=np.random.default_rng(a.seed+epoch).permutation(len(train))
        for s in [train[i] for i in order]+dev:
            # The completed prefix is verified by (epoch, session), including after restarts.
            done_key=(epoch,s['session'])
            if done_key in completed:continue
            start=time.perf_counter();mode=s['split']=='train';model.train(mode)
            with tempfile.TemporaryDirectory(prefix='patse_dns_') as cache:
                x,y,mask,material=render(s,cfg['dns_commit'],cache)
            batches=list(windows(s,x,y,mask))
            if mode:
                seq=np.random.default_rng([a.seed,epoch,s['seed']]).permutation(len(batches))
            else:seq=range(len(batches))
            total=0.
            with (nullcontext() if mode else torch.inference_mode()):
                for j in seq:
                    batch=batches[j]
                    if mode:total+=train_batch(model,optimizer,batch,1e-8,5.,'cuda')['loss']
                    else:total+=float(objective(model,batch,1e-8,'cuda')[0])
            item=dict(epoch=epoch,session=s['session'],split=s['split'],windows=len(batches),sum_loss=total,
                      seconds=time.perf_counter()-start,**material)
            done.append(item)
            completed.add(done_key)
            at_end=s is dev[-1]
            if at_end:
                val=[d for d in done if d['epoch']==epoch and d['split']=='dev']
                loss=sum(d['sum_loss'] for d in val)/sum(d['windows'] for d in val)
                if loss<best:
                    best=loss
                    atomic_save(dict(kind='patse_supervised_dev_best',state_dict=model.state_dict(),config=protocol['model'],
                        protocol_sha256=digest(path),epoch=epoch,dev_loss=loss),folder/'best.pt')
            if stopped or at_end or len(done)%10==0 or len(done)==1:
                atomic_save(dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(),rooms=done,
                                 best_dev_loss=best),folder/'latest.pt')
                (folder/'room_history.json').write_text(json.dumps(done)+'\n')
            state=dict(completed_rooms=len(done),total_rooms=a.epochs*len(plan),latest=item,protocol_sha256=digest(path),
                       resume_from_last_saved_room=True,full_training_complete=False)
            temp=folder/'state.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(folder/'state.json')
            print(epoch,s['session'],len(batches),total/max(1,len(batches)),flush=True)
            if stopped:return
    receipt=dict(epochs=a.epochs,training_rooms=len(train),dev_rooms=len(dev),completed_room_passes=len(done),
        updates=sum(d['windows'] for d in done if d['split']=='train'),best_dev_loss=best,
        checkpoint_sha256=digest(folder/'best.pt'),all_declared_passes_complete=True,original_paper_reproduction=False)
    (folder/'completion.json').write_text(json.dumps(receipt,indent=2)+'\n')


def finished_keys(rows):
    return {(d['epoch'],d['session']) for d in rows}


if __name__=='__main__':
    main()
