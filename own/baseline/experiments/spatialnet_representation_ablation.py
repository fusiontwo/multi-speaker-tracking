"""Isolate inter-channel cues and band-specific residuals in an actually trained SpatialNet."""
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines.spatialnet.system import SpatialSystem
from evaluation.io import digest,write_jsonl
from evaluation.metrics import si_sdr

M=Path('results/metrics')
OUT=M/'spatialnet_representation_ablation'
CFG=Path('configs/spatialnet_representation_ablation.json')
SOURCE=Path('data_external/notsofar_simulation_ranges/receipt.json')
LONG=Path('data_external/notsofar_long_context/receipt.json')


def intervene_features(x,action):
    pairs=x.reshape(*x.shape[:-1],-1,2).contiguous()
    z=torch.view_as_complex(pairs)
    ref=z[...,0:1]
    if action=='remove_IPD':y=torch.polar(z.abs(),ref.angle().expand_as(z.real))
    elif action=='remove_ILD':y=torch.polar(ref.abs().expand_as(z.real),z.angle())
    else:raise ValueError(action)
    y=y.clone();y[...,0]=ref[...,0]
    return torch.view_as_real(y).reshape_as(x)


def intervention(net,action,stack):
    if action in ('remove_IPD','remove_ILD'):
        original=net.spectra
        def masked(wav):
            x,norm,length=original(wav)
            return intervene_features(x,action),norm,length
        stack.enter_context(patch.object(net,'spectra',masked))
    elif action=='remove_cross_band':
        for layer in net.arch.layers:
            stack.enter_context(patch.object(layer,'_fconv',lambda module,x:torch.zeros_like(x)))
            stack.enter_context(patch.object(layer,'_full',lambda x:torch.zeros_like(x)))
    elif action=='remove_narrow_band':
        for layer in net.arch.layers:
            stack.enter_context(patch.object(layer,'_tsa',lambda x,mask:(torch.zeros_like(x),None)))
            stack.enter_context(patch.object(layer,'_tconvffn',lambda x:torch.zeros_like(x)))
    elif action!='full':raise ValueError(action)


def cluster_interval(values,groups):
    labels=sorted(set(groups));v=np.asarray(values,dtype=float);g=np.array(groups)
    totals=np.array([(v[g==z].sum(),(g==z).sum()) for z in labels])
    boot=totals[np.random.default_rng(2026).integers(0,len(totals),(2000,len(totals)))].sum(1)
    return np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist() if len(totals)>1 else None


def main():
    cfg=json.loads(CFG.read_text());actions=cfg['actions'];OUT.mkdir(exist_ok=True)
    ck=M/'spatialnet_thousand_updates_libricss/model.pt'
    if digest(ck)!=json.loads((ck.parent/'protocol.json').read_text())['weights']:raise ValueError('Checkpoint mismatch')
    records=json.loads(SOURCE.read_text())['records']+json.loads(LONG.read_text())['records']
    train={r['source'] for r in records if r['split']=='train'};val={r['source'] for r in records if r['split']=='val'}
    if len(records)!=24 or len(train)!=3 or len(val)!=9 or train&val:raise ValueError('Invalid original simulation split')
    state=torch.load(ck,map_location='cpu',weights_only=True);net=SpatialSystem(state['config']);net.load_state_dict(state['state_dict'],strict=True);net.eval()
    torch.set_num_threads(2);torch.manual_seed(2026)
    protocol=dict(cfg_sha256=digest(CFG),checkpoint_sha256=digest(ck),code_sha256=digest(__file__),source_sha256=[digest(SOURCE),digest(LONG)],train=sorted(train),val=sorted(val))
    lock=OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError('Changed ablation')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    frameinfo=[];probes={k:[] for k in ['raw_log_power']+actions};scores=[];receipts=[]
    for r in records:
        if digest(r['arrays'])!=r['arrays_sha256']:raise ValueError('Original simulation input changed')
        arrays=np.load(r['arrays']);meta=json.loads(Path(r['metadata']).read_text())['columns']
        lo=(r['frames']-48000)//2;sl=slice(lo,lo+48000)
        mix=arrays['mixture'][sl].astype(np.float32)/float(meta['mixture_scale']['values'])
        target=arrays['gt_spk_direct_early_echoes'][sl,0,:].astype(np.float32)/float(meta['gt_spk_direct_early_echoes_scale']['values'])
        activity=arrays['gt_spk_activity_scores'][sl]
        if mix.shape!=(48000,7):raise ValueError('Expected original seven microphones')
        x=torch.from_numpy(mix.T.copy())[None]
        with torch.inference_mode():mag=net.stft.stft(x[:,0])[0][0].abs().clamp_min(1e-12).log().T.numpy()
        samples=np.arange(len(mag))*256;keep=(samples>=256)&(samples+256<48000)
        labels=activity[samples.clip(0,47999)]
        keep&=(labels!=0).all(1)
        ids=np.flatnonzero((activity[256:-256]>0).any(0))
        probes['raw_log_power'].append(mag[keep])
        info=dict(source=r['source'],split=r['split'],start_sample=r['start_sample']+lo)
        frameinfo.extend(dict(info,frame=int(k),concurrent=int((labels[k]>0).sum())) for k in np.flatnonzero(keep))
        for action in actions:
            tick=time.perf_counter()
            with torch.inference_mode(),ExitStack() as stack:
                intervention(net,action,stack)
                waves,features=net(x,return_representation=True)
                if action=='full':
                    official=net(x)
                    if not torch.equal(official,waves):raise ValueError('Ablation harness changed intact network output')
            probes[action].append(features[0].mean(0).numpy()[keep])
            receipt=dict(info,action=action,frames=int(keep.sum()),source_slots=len(ids),seconds=time.perf_counter()-tick)
            receipts.append(receipt)
            if r['split']=='train' or not len(ids):continue
            est=waves[0].numpy()[:,256:-256]
            mat=np.array([[si_sdr(target[256:-256,j],y) for y in est] for j in ids])
            if not np.isfinite(mat).all():raise ValueError('Invalid SI-SDR target matrix')
            a,b=linear_sum_assignment(-mat);assigned=dict(zip(a,b))
            for i,j in enumerate(ids):
                stream=assigned.get(i);before=si_sdr(target[256:-256,j],mix[256:-256,0])
                scores.append(dict(info,action=action,slot=int(j),active_slots=len(ids),reference_SI_SDR=float(before),
                    stream=None if stream is None else int(stream),gain=None if stream is None else float(mat[i,stream]-before)))
        print(r['split'],r['source'],r['start_sample'],flush=True)
    data=pd.DataFrame(frameinfo);trainmask=data.split.eq('train').to_numpy();testmask=~trainmask
    raw_y=data.concurrent.to_numpy()
    feats={k:np.concatenate(v,axis=0) for k,v in probes.items()}
    fits={k:make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=500,random_state=2026)).fit(z[trainmask],raw_y[trainmask]) for k,z in feats.items()}
    readout=data[testmask].copy();summary=[];native=fits['full'].predict(feats['full'][testmask])
    for k,z in feats.items():
        for read in (['refit'] if k=='raw_log_power' else ['refit','same_full_readout']):
            pred=(fits[k] if read=='refit' else fits['full']).predict(z[testmask])
            ref=raw_y[testmask];hit=pred==ref;delta=hit.astype(float)-(native==ref)
            readout[k+'_'+read]=pred
            summary.append(dict(representation=k,readout=read,n=len(pred),correct=int(hit.sum()),accuracy=float(hit.mean()),
                delta_vs_intact=float(delta.mean()),paired_scene_CI95=cluster_interval(delta,readout.source)))
    sc=pd.DataFrame(scores);eligible=sc[sc.active_slots.le(2)].pivot(index=['source','start_sample','slot'],columns='action',values='gain')
    if eligible.isna().any().any():raise ValueError('Missing capacity-matched target')
    acoustic=[]
    for k in actions:
        change=eligible[k]-eligible.full
        acoustic.append(dict(action=k,targets=len(change),scenes=len(set(eligible.index.get_level_values('source'))),mean_gain=float(eligible[k].mean()),
            delta_vs_intact=float(change.mean()),paired_scene_CI95=cluster_interval(change,eligible.index.get_level_values('source'))))
    readout.to_csv(OUT/'frame_predictions.csv',index=False);sc.to_csv(OUT/'source_scores.csv',index=False);write_jsonl(OUT/'execution.jsonl',receipts)
    (OUT/'summary.json').write_text(json.dumps(dict(probes=summary,acoustic=acoustic,training_scenes=3,validation_scenes=9,source_rows=len(scores),
        protocol_sha256=digest(lock),frames_sha256=digest(OUT/'frame_predictions.csv'),sources_sha256=digest(OUT/'source_scores.csv'),
        timings_sha256=digest(OUT/'execution.jsonl'),scope='Frozen 1,000-update model with inference-only ablations. Probe fitting uses three training scenes and cluster intervals condition on validation scenes. Capacity-matched SI-SDR estimates use true source permutation and microphone-zero direct/early reference images.'),indent=2)+'\n')


if __name__=='__main__':main()
