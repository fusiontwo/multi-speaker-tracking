"""Train the full original NSD network on disjoint annotated training-set simulations."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import time

import kaldiio
import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from baselines.mca_dcf_ds.adaptation_corpus import training_starts
from baselines.mca_dcf_ds.kd_adaptation import validate_batch
from baselines.mca_dcf_ds.session_nsd import BANK,select_speakers
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
from evaluation.io import digest
from experiments.mca_teacher_corpus import CFG,OUT as DATA
from scripts.serial_experiments import save

OUT=Path('results/metrics/mca_reconstructed_teacher')
PARENT=Path('checkpoints/dcf_ds/SC_DCF_DS.model')


def checkpoint(file,state):
    tmp=file.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
    tmp.replace(file)


@lru_cache(maxsize=8)
def arrays(path):
    with np.load(path) as z:
        return {k:z[k] for k in ('fbank','ivectors','initial_activity')}


def window(item,start,bank,seed):
    z=arrays(DATA/item['key']/'features.npz')
    y=z['initial_activity'][:,start:start+800]
    chosen=select_speakers(y)
    rng=np.random.default_rng([seed,item['index'],start])
    padding=rng.choice(len(bank),4-len(chosen),replace=False)
    labels=np.concatenate([y[chosen],np.zeros((len(padding),800),np.float32)])
    initial=labels.copy();initial[:,y.sum(0)>=2]=0.
    return dict(fbank=z['fbank'][start:start+800].T,ivectors=np.concatenate([z['ivectors'][chosen],bank[padding]]),
                initial_activity=initial,labels=labels)


def epoch_run(model,optimizer,items,bank,cfg,epoch,training):
    gen=np.random.default_rng([cfg['seed'],epoch])
    schedule=[]
    for i in gen.permutation(len(items)) if training else range(len(items)):
        item=items[i];starts=training_starts(item['frames'])
        if training:gen.shuffle(starts)
        schedule.extend((item,t) for t in starts)
    model.train(training)
    size=cfg['batch_size'];total=0.;tick=time.perf_counter()
    for idx in range(0,len(schedule),size):
        batch=[window(it,t,bank,cfg['seed']+(epoch if training else 0)) for it,t in schedule[idx:idx+size]]
        values={k:torch.as_tensor(np.stack([s[k] for s in batch]),dtype=torch.float32,device='cuda') for k in batch[0]}
        f,e,p,y=validate_batch(values)
        with torch.set_grad_enabled(training):
            if training:optimizer.zero_grad(set_to_none=True)
            loss=binary_cross_entropy_with_logits(model(f,e,p),y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite NSD objective')
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
        total+=float(loss.detach())*len(batch)
    torch.cuda.synchronize()
    return dict(windows=len(schedule),steps=(len(schedule)+size-1)//size,BCE=total/len(schedule),seconds=time.perf_counter()-tick)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--first',action='store_true')
    ap.add_argument('--output', type=Path, help='Directory for independent teacher training')
    a=ap.parse_args()
    cfg=json.loads(CFG.read_text())
    data_receipt=DATA/('first_scene.json' if a.first else 'completion.json')
    data=json.loads(data_receipt.read_text())
    out=a.output or (OUT/'first_train_scene' if a.first else OUT)
    out.mkdir(parents=True,exist_ok=True)
    roster={'train':[],'dev':[]}
    for i,(k,h) in enumerate(sorted(data['receipts'].items())):
        d=DATA/k;meta=json.loads((d/'complete.json').read_text())
        if digest(d/'complete.json')!=h or digest(d/'features.npz')!=meta['features_sha256']:raise ValueError('Different teacher corpus')
        roster[meta['split']].append(dict(key=k,index=i,frames=meta['frames']))
    if (len(roster['train']),len(roster['dev']))!=((1,0) if a.first else (72,36)):
        raise ValueError('Incomplete train/dev roster')
    with kaldiio.ReadHelper('ark:'+BANK) as reader:bank=np.stack([v for _,v in reader]).reshape(-1,100).astype(np.float32)
    model,info=load_predecessor_nsd(PARENT)
    torch.set_num_threads(2)
    torch.manual_seed(cfg['seed'])
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    modelcfg=dict(info['config'])
    for key in ('embedding_path1','embedding_path2'):modelcfg[key]=str(Path(modelcfg[key]).relative_to(Path('vendor/nsd_ms2s').resolve()))
    p=out/'protocol.json';protocol=dict(config_sha256=digest(CFG),parent_sha256=digest(PARENT),corpus_sha256=digest(data_receipt),
        code_sha256=digest(__file__),kaldi_padding_bank_sha256=digest(BANK),optimizer='Adam, BCE averaged over four streams and 800 frames, gradient norm 5',
        selection='Lowest held-out development BCE among the three trained epochs. Entire meetings assigned to one split; the actual published train and development rosters share some speakers.',
        scope='Locally reconstructed teacher with independently optimized weights. Single original initialization SHA is shared with the qualified student. No published teacher identity or accuracy claimed.')
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Changed teacher recipe')
    save(p,protocol)
    latest=out/'latest.pt';history=[]
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=True)
        if state['protocol_sha256']!=digest(p):raise ValueError('Different saved teacher run')
        model.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer']);history=state['history']
        torch.set_rng_state(state['host_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);del state
    epochs=1 if a.first else cfg['epochs']
    for epoch in range(len(history)+1,epochs+1):
        train=epoch_run(model,opt,roster['train'],bank,cfg,epoch,True)
        dev=None if a.first else epoch_run(model,opt,roster['dev'],bank,cfg,epoch,False)
        row=dict(epoch=epoch,training=train,development=dev)
        if not a.first and (not history or dev['BCE']<min(h['development']['BCE'] for h in history)):
            checkpoint(out/'selected.pt',dict(model=model.state_dict(),configs=modelcfg,epoch=epoch,protocol_sha256=digest(p)))
        history.append(row)
        if a.first:
            file=out/'one_scene.pt'
            checkpoint(file,dict(model=model.state_dict(),configs=modelcfg,protocol_sha256=digest(p)))
            save(out/'completion.json',dict(epochs=1,history=history,checkpoint_sha256=digest(file),original_teacher=False,
                scope='Full NSD optimization on the first actual training mixture. Separate feasibility run with no validation selection.'))
            return
        checkpoint(latest,dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,
            host_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),protocol_sha256=digest(p)))
        print(json.dumps(row),flush=True)
    if not a.first:
        record=dict(checkpoint_sha256=digest(out/'selected.pt'),training_role='single_speaker_training_set_simulation_teacher',
            checkpoint_format='author_nsd_model_and_configs',training_data_source=str(data_receipt),training_recording_ids=[r['key'].split('/')[1] for r in roster['train']],
            source_references=[str(CFG),str(p),str(data_receipt)],author_checkpoint=False,development_selection='Minimum held-out BCE in full local training history',
            original_training_reproduction=False,warm_start_sha256=digest(PARENT),history=history)
        save(out/'teacher_manifest.json',record)
    save(out/'completion.json',dict(epochs=epochs,history=history,optimizer_checkpoint_sha256=digest(latest),original_teacher=False,
        independently_optimized=True,teacher_manifest_sha256=None if a.first else digest(out/'teacher_manifest.json')))

if __name__=='__main__':main()
