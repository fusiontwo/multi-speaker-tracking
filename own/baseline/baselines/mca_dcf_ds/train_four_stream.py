"""Train the 12.8 s / four-output MC configuration on the supervised, registered local crops."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from baselines.mca_dcf_ds.upstream import MCSeparator
from baselines.mca_dcf_ds.paper_objective import paper_joint_loss
from baselines.mca_dcf_ds.author_mvdr import beamform
from evaluation.io import digest
from evaluation.metrics import si_sdr
from experiments.mca_joint_long_context import inputs, checkpoint, CFG
from experiments.mca_joint_original_crops import PARENT,summarize
from experiments.mca_joint_nf_comparison import training_inputs
from experiments.mca_simulation_spatial_oracle import waveform
from scripts.serial_experiments import save


def align_slots(example, permutation):
    # These native scenes have three annotated clean source images. The unused
    # fourth allocation has an inactive target. NSD enrollment includes its pad.
    item=dict(example)
    for name in ('ref','labels'):
        x=item[name]
        if x.shape[1]!=3:raise ValueError('Expected a fully annotated three-source simulation')
        item[name]=torch.cat([x,torch.zeros_like(x[:,:1])],dim=1).index_select(1,permutation)
    for name in ('prior','emb'):
        if item[name].shape[1]!=4:raise ValueError('Expected four native NSD enrollments')
        item[name]=item[name].index_select(1,permutation)
    return item


def predictions(nsd,mc,a):
    prob=nsd(a['fbank'],a['emb'],a['prior']).sigmoid().index_select(-1,a['select'])
    if prob.shape[1]!=4:raise ValueError('Incomplete joint posterior')
    masks=mc(a['mix'],prob)
    ok=a['valid']
    loss=paper_joint_loss(prob[:,:,ok],a['labels'][:,:,ok],masks['speech_masks'][...,ok],a['ref'][...,ok],1.)
    return loss,masks


def run_epoch(nsd,mc,rows,optimizer,epoch,seed):
    train=optimizer is not None
    nsd.train(train);mc.train(train)
    rng=np.random.default_rng([seed,epoch]); trace=[]
    for i in (rng.permutation(len(rows)) if train else range(len(rows))):
        key,example=rows[i];perm=torch.as_tensor(rng.permutation(4) if train else np.arange(4))
        a={k:v.cuda() for k,v in align_slots(example,perm).items()}
        with torch.set_grad_enabled(train):
            if train:optimizer.zero_grad(set_to_none=True)
            loss,_=predictions(nsd,mc,a)
            if train:
                loss['total'].backward()
                for net in (nsd,mc):
                    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
                    if not norm>0:raise ValueError('Missing gradient')
                optimizer.step()
        trace.append(dict(key=key,frames=int(a['valid'].sum()),total=float(loss['total'].detach()),
                          mask_mae=float(loss['mask_mae'].detach()),activity_bce=float(loss['bce'].detach())))
    return summarize(trace)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results/metrics/baseline_qualification/mca_four'))
    out=p.parse_args().out;out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads(CFG.read_text())
    nsd,unused,settings,parts,records=inputs(cfg);del unused
    train,support=training_inputs(parts,records,cfg);valid=parts['val']
    mc=MCSeparator(channels=7,speakers=4,conformer_config=settings).cuda()
    parent=torch.load(PARENT,weights_only=True,map_location='cpu',mmap=True)
    prefix='css_model.executor.nnet.'
    src={k[len(prefix):]:v for k,v in parent['model'].items() if k.startswith(prefix)}
    init=mc.network.state_dict()
    common={k:v for k,v in init.items() if k in src and v.shape==src[k].shape}
    skipped=set(init)-set(common)
    if not common or any(k.startswith('conformer.encoders.') for k in skipped):raise ValueError('Incomplete encoder trunk')
    for k in common:init[k]=src[k]
    mc.network.load_state_dict(init,strict=True)
    policy=dict(epochs=cfg['epochs'],lr=cfg['learning_rate'],settings=settings,slots=4,window_s=12.8,
        weight_source=digest(PARENT),copied_tensors=len(common),initialized_layers=sorted(skipped),
        train=[k for k,_ in train],validation=[k for k,_ in valid],seed=cfg['seed'],code=digest(__file__),
        weight_selection='Minimum held-out joint loss, first tie; compare pretraining initialization within same validation set. Validation SI-SDR is diagnostic.',
        scope='Local warm start from shape-identical SC trunk parameters. No frequency expansion. NSD from SC checkpoint. Native three-source scenes plus an inactive fourth enrollment; permutation matches input speakers and targets together.')
    prot=out/'protocol.json'
    if prot.exists() and json.loads(prot.read_text())!=policy:raise ValueError('Changed run')
    save(prot,policy)
    opt=torch.optim.Adam([*nsd.parameters(),*mc.parameters()],lr=cfg['learning_rate'])
    hist=[];best=float('inf');tick=perf_counter()
    for epoch in range(1+cfg['epochs']):
        fit=run_epoch(nsd,mc,train,opt,epoch,cfg['seed']) if epoch else None
        val=run_epoch(nsd,mc,valid,None,epoch,cfg['seed'])
        hist.append(dict(epoch=epoch,train=fit,validation=val,elapsed_s=perf_counter()-tick))
        if epoch and val['total']<best:
            best=val['total'];best_epoch=epoch
            checkpoint(out/'selected.pt',dict(nsd=nsd.model.state_dict(),mc=mc.state_dict(),epoch=epoch,conformer=settings,slots=4,protocol_sha256=digest(prot)))
        save(out/'history.json',hist);print(epoch,val,flush=True)
    chosen=torch.load(out/'selected.pt',weights_only=True,map_location='cpu',mmap=True)
    mc.load_state_dict(chosen['mc']);nsd.model.load_state_dict(chosen['nsd'])
    rows=[]
    for key,example in valid:
        a={k:v.cuda() for k,v in align_slots(example,torch.arange(4)).items()}
        with torch.inference_mode():loss,masks=predictions(nsd,mc,a)
        spec=example['mix'][0].permute(0,2,1).numpy().astype(np.complex128)
        y,_=beamform(spec,masks['speech_masks'][0].cpu().numpy().astype(float),masks['noise_mask'][0,None].cpu().numpy().astype(float))
        raw=waveform(spec[0]);r=records[key]
        scale=json.loads(Path(r['metadata']).read_text())['columns']['gt_spk_direct_early_echoes_scale']['values']
        with np.load(r['arrays']) as z:ref=z['gt_spk_direct_early_echoes'][1024:1024+len(raw),0,:]/float(scale)
        for slot in range(3):
            signal=ref[:,slot]
            if not np.mean(signal**2)>1e-12:continue
            rows.append(dict(window=key,slot=slot,raw=si_sdr(signal,raw),separated=si_sdr(signal,waveform(y[slot]))))
    df=pd.DataFrame(rows);df.to_csv(out/'validation_sources.csv',index=False)
    save(out/'summary.json',dict(epochs=cfg['epochs'],updates=cfg['epochs']*len(train),best_epoch=best_epoch,
        train_windows=len(train),dev_windows=len(valid),initial_loss=hist[0]['validation'],selected_loss=hist[best_epoch]['validation'],
        seconds=hist[-1]['elapsed_s'],gpu_peak_bytes=torch.cuda.max_memory_allocated(),targets=len(df),
        raw_si_sdr=df.raw.mean(),separated_si_sdr=df.separated.mean(),gain=(df.separated-df.raw).mean(),
        checkpoint_sha256=digest(out/'selected.pt'),protocol_sha256=digest(prot),source_table_sha256=digest(out/'validation_sources.csv')))


if __name__=='__main__':main()
