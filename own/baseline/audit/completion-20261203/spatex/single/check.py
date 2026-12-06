"""Reconstruct the original fixed-4 training sampler and observe the released data and loss inputs."""
import hashlib
import importlib.util
import json
import math
import os
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DIRECTION = ROOT / 'audit/spatex-full-pair-training/direction'
TREE = (ROOT / '.artifacts/src/spatex').resolve()
TRAIN = ROOT / '.artifacts/outputs/spatex-fixed4-retrain-20261202/run'
sys.path.insert(0, str(TREE))
from src.training import dataset, network_TACDeFTAN2, train
import numpy as np
import pyroomacoustics as pra
import torch

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def roster(size, base):
    rows = []
    for epoch, limit in enumerate((3600, 2400)):
        seed = train._process_seed(train._epoch_seed(base, epoch), 0)
        gen = torch.Generator().manual_seed(seed)
        loader = torch.utils.data.DataLoader(range(size), batch_size=1, shuffle=True, generator=gen)
        indices = [int(batch.item()) for batch in loader][:limit]
        check = torch.Generator().manual_seed(seed)
        torch.empty((), dtype=torch.int64).random_(generator=check)
        assert indices == torch.randperm(size, generator=check)[:limit].tolist()
        rows.extend((epoch, idx) for idx in indices)
    return rows

def visit(module, ds, epoch, idx):
    ds.set_epoch(epoch)
    paths, positions, centers = [], [], []
    original_load = module._load_wav
    original_add = pra.ShoeBox.add_source
    def load(path, *args, **kwargs):
        paths.append(Path(path).stem)
        return original_load(path, *args, **kwargs)
    def add(room, position, *args, **kwargs):
        centers.append(room.mic_array.R.mean(axis=1)[:2])
        positions.append(position[:2])
        return original_add(room, position, *args, **kwargs)
    with patch.object(module, '_load_wav', load), patch.object(pra.ShoeBox, 'add_source', add):
        item = ds[idx]
    directions = item['metadata']['source_azimuths_deg']
    assert len(positions) == len(directions) == 3 and len(paths) == 4
    dx, dy = (np.array(positions) - centers).T
    bearings = np.rad2deg(np.arctan2(dx, dy)) % 360
    delta = np.abs((bearings-directions+180)%360-180)
    return item, paths, delta.tolist(), bearings.tolist()

def cue(angle, width, alpha):
    angle = math.radians(round(angle)%360)
    scales = alpha * 10000.0 ** (-np.arange(0, width, 2) / width)
    vector = np.column_stack([np.sin(math.sin(angle)*scales),np.sin(math.cos(angle)*scales)]).ravel()
    return vector / np.linalg.norm(vector)

def independent_activity(waves, win, hop):
    mono = waves[np.argmax(np.sum(waves.astype('float64')**2,axis=1))]
    rest = win - (hop + len(mono)%win)%win
    padded = np.pad(mono,(hop,hop+rest))
    centered = np.pad(padded,(win//2,win//2),mode='reflect')
    frames = np.lib.stride_tricks.sliding_window_view(centered,win)[::hop]
    power = (np.abs(np.fft.rfft(frames*np.hanning(win+1)[:-1],axis=1))**2).sum(1)
    log_energy = 10*np.log10(np.maximum(power,1e-10))
    return log_energy > log_energy.max()-30

def verify(item, paths, errors, angles, net, cfg):
    images = item['source_components']
    normal = {k:v for k,v in item.items() if k not in ('source_components','source_directions')}
    batch = dataset.array_agnostic_collate_fn([normal])
    mixture, ref, _, direction, mask, _, _ = dataset.unpack_batch(batch)
    assert dataset.model_auxiliary_kwargs(batch)=={}
    speakers = [x.split('-')[0] for x in paths]
    speaker_ok = speakers[0]==speakers[1] and paths[0]!=paths[1] and len(set([speakers[0],*speakers[2:]]))==3
    source_ok = torch.equal(ref[0],images[0]) and torch.equal(mixture[0],(images[0]+images[1])+images[2])
    mask_ok = mask[0].tolist()==[1]*4+[0]*4 and not images[:,4:].count_nonzero().item()
    requested = item['metadata']['source_azimuths_deg']
    code_error = float(np.max(np.abs(direction[0].numpy()-cue(requested[0],direction.shape[-1],cfg['alpha']))))
    power = images[:,:4].double().square().mean((-1,-2)).numpy()
    sir = (10*np.log10(np.maximum(power[0],1e-300)/np.maximum(power[1:],1e-300))).tolist()
    pad,_ = net.pad_signal(mixture)
    frames = 1+pad.shape[-1]//net.hop
    native = net._compute_oracle_activity(ref,mask,frames)[0].numpy()
    independent = independent_activity(images[0,:4].numpy(),net.win,net.hop)
    assert len(native)==len(independent)==frames
    return dict(paths=paths,binding_ok=bool(speaker_ok),source_ok=source_ok,mask_ok=mask_ok,
                requested=requested,physical=angles,physical_error=errors,cue_error=code_error,
                sample_seed=item['metadata']['sample_seed'],activity_disagreements=int(np.count_nonzero(native!=independent)),
                activity_frames=int(frames),target_rank=int(1+(power[1:]>power[0]).sum()),sir=sir,
                sir_metadata_disagreement=abs(sir[-1]-item['metadata']['sir_db']),zero_power=int((power<1e-12).sum()))

def publish(db, fp):
    rows=[json.loads(x[0]) for x in db.execute('select data from checks order by pos')]
    if not rows:
        return
    report={'fingerprint':fp,'expected':6000,'complete':len(rows),'epochs':{}}
    for epoch in {r['epoch'] for r in rows}:
        group=[r for r in rows if r['epoch']==epoch]
        report['epochs'][epoch]=dict(n=len(group),speaker_errors=sum(not r['binding_ok'] for r in group),
            source_errors=sum(not r['source_ok'] for r in group),mask_errors=sum(not r['mask_ok'] for r in group),
            cue_errors=sum(r['cue_error']>3e-5 for r in group),activity_errors=sum(r['activity_disagreements'] for r in group),
            activity_frames=sum(r['activity_frames'] for r in group),target_rank=Counter(r['target_rank'] for r in group),
            rendered_target_mismatch=sum(r['physical_error'][0]>1e-8 for r in group),
            changed_target_degree_bin=sum(round(r['requested'][0])%360!=round(r['physical'][0])%360 for r in group),
            corrected_geometry_cases=sum('fixed_error' in r for r in group),
            max_fixed_error=max([0]+[max(r['fixed_error']) for r in group if 'fixed_error' in r]),
            sir_errors=sum(r['sir_metadata_disagreement']>.01 for r in group),silent_images=sum(r['zero_power'] for r in group))
    tmp=HERE/'population.tmp'
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(HERE/'population.json')

def run():
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    cfg=json.loads((TRAIN/'config.json').read_bytes())
    seed=cfg['random_seed']
    data=cfg['train_data']
    assert seed==230 and data['num_samples']==10000 and cfg['batch_size']==cfg['gradient_accumulation_steps']==8
    files=[Path(__file__),HERE/'registration.md',TRAIN/'config.json',TRAIN/'train.log',
           Path(dataset.__file__),Path(network_TACDeFTAN2.__file__),Path(train.__file__),DIRECTION/'preserve-rendered-azimuth.patch']
    fp=hashlib.sha256(json.dumps([sha(p) for p in files]).encode()).hexdigest()
    db=sqlite3.connect(HERE/'population.sqlite')
    db.execute('create table if not exists checks (pos integer primary key, fp text, data text)')
    assert all(x[0]==fp for x in db.execute('select distinct fp from checks'))
    order=roster(data['num_samples'],seed)
    src=dataset.LibriSpeechTSEDataset(**data,random_seed=seed,return_source_components=True)
    net=network_TACDeFTAN2.Net(**cfg['model_params']).eval()
    with TemporaryDirectory(dir=HERE) as tmp:
        target=Path(tmp)/'dataset.py'
        subprocess.run(['patch','--quiet','-o',str(target),dataset.__file__,str(files[-1])],check=True)
        spec=importlib.util.spec_from_file_location('fixed_geometry_source',target)
        fixed=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixed)
        fixed_ds=fixed.LibriSpeechTSEDataset(**data,random_seed=seed,return_source_components=True)
        existing=db.execute('select count(*) from checks').fetchone()[0]
        for pos,(epoch,idx) in enumerate(order):
            if pos<existing:
                continue
            item, paths, errors, angles=visit(dataset,src,epoch,idx)
            r=verify(item,paths,errors,angles,net,data)
            if pos==0:
                bare=dataset.LibriSpeechTSEDataset(**data,random_seed=seed)
                one=bare[idx]
                assert all(torch.equal(item[k],one[k]) for k in ['mixture','target','enrollment','azim_vec','mic_xyz','mic_mask'])
                wrong={**item,'target':item['source_components'][1],'azim_vec':src._get_azim_vector(r['requested'][1])}
                neg=verify(wrong,[paths[0],paths[2],paths[1],paths[3]],errors,angles,net,data)
                assert not neg['binding_ok'] and not neg['source_ok'] and neg['cue_error']>3e-5
            if max(errors)>1e-8:
                new,p2,e2,_=visit(fixed,fixed_ds,epoch,idx)
                assert p2==paths and torch.equal(new['enrollment'],item['enrollment']) and torch.equal(new['azim_vec'],item['azim_vec'])
                assert max(e2)<1e-8
                r['fixed_error']=e2
            r.update(epoch=epoch,index=idx)
            db.execute('insert into checks values (?,?,?)',(pos,fp,json.dumps(r)))
            db.commit()
            if pos%40==0 or pos==5999:
                publish(db,fp)
    db.close()

if __name__=='__main__':
    with torch.inference_mode():
        run()
