"""Known-answer fixed-identity separation before any repeat ASR on real meetings."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import tempfile

import kaldiio
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import fftconvolve
from scipy.signal.windows import kaiser

from baselines.mca_dcf_ds import repair_noise_head as repair
from baselines.mca_dcf_ds.author_mvdr import beamform
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd, MCSeparator
from baselines.mca_dcf_ds.windowed_nsd import WindowedNSD
from baselines.mca_dcf_ds.adaptation_session_features import native_fbank
from baselines.mca_dcf_ds.session_nsd import BANK
from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.metrics import si_sdr
from experiments.mca_joint_original_crops import PARENT
from experiments.mca_joint_features import DATA, read, pcm16
from experiments.notsofar_adapted_separation import invert_interior, separate as legacy_separate
from baselines.mca_dcf_ds.continuous_mc import separate
from scripts.serial_experiments import save

CFG=Path('configs/mca_separation_acceptance.json')
ROOT=repair.BASE.parent/'mca_acceptance'


def slices(w,sr):
    n=round(4.8*sr);win=sr//4
    off=np.arange(0,len(w)-n,win)
    energy=np.r_[0.,np.cumsum(w.astype(float)**2)]
    best=[]
    for _ in range(3):
        if not len(off):raise ValueError('Three disjoint recordings required')
        # Prefer sustained speech across the whole window over a single loud syllable.
        parts=np.linspace(0,n,9,dtype=int)
        power=(energy[off[:,None]+parts[1:]]-energy[off[:,None]+parts[:-1]])/np.diff(parts)
        at=int(off[np.argmax(np.sqrt(power).mean(1))]);best.append(at)
        off=off[np.abs(off-at)>n+sr]
    return best


def fixture(cfg):
    sr=cfg['sr'];n=round(cfg['seconds']*sr);a=round(cfg['overlap_start_s']*sr);b=round(cfg['overlap_end_s']*sr)
    sess=sorted((s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss' and s['split']=='dev'),key=lambda x:x['session'])[0]
    path=Path(sess['references']['clean_path'])
    waves,rate=sf.read(path,dtype='float32',always_2d=True)
    if rate!=sr or waves.shape[1]!=8:raise ValueError('Expected eight separate clean playback stems')
    dry=[];enroll=[];roster=[]
    for k in range(4):
        w=waves[:,k];i,j,q=slices(w,sr);full=np.zeros(n);solo=round(1.4*sr)
        full[k*solo:(k+1)*solo]=w[j:j+solo]
        full[a:b]=w[q:q+b-a]
        gain=.035/np.sqrt(np.mean(full[a:b]**2))
        dry.append(full*gain);enroll.append(w[i:i+b-a])
        roster.append(dict(source_track=k,enrollment_sample=i,solo_sample=j,target_sample=q,gain=float(gain)))
    angle=np.arange(6)*np.pi/3
    mics=np.r_[[[0.,0.]],cfg['radius_m']*np.stack([np.cos(angle),np.sin(angle)],axis=1)]
    images=[];lags=np.arange(-32,33)
    for ang,x in zip(cfg['angles_deg'],dry,strict=True):
        v=np.deg2rad(ang);delays=-(mics@np.array([np.cos(v),np.sin(v)]))*sr/cfg['speed_m_s']
        def delay(d):
            kernel=np.sinc(lags-d)*kaiser(len(lags),8.6)
            return fftconvolve(x,kernel/kernel.sum(),mode='same')
        images.append(np.stack([delay(d) for d in delays],axis=1))
    record=next(r for r in read(DATA)['records'] if r['split']=='val')
    if digest(record['arrays'])!=record['arrays_sha256']:raise ValueError('Changed validation noise')
    with np.load(record['arrays']) as z:
        noise=z['gt_noise'].astype(float)/float(read(record['metadata'])['columns']['gt_noise_scale']['values'])
    if noise.shape!=(n,7) or np.std(noise[a:b,0])==0:raise ValueError('Native validation noise')
    return np.asarray(images),enroll,noise,dict(clean=str(path),clean_sha256=digest(path),source_session=sess['session'],
        noise=str(record['arrays']),noise_sha256=record['arrays_sha256'],stems=roster)


def enrollment(waves,work,sr):
    length=len(waves[0]);p=work/'enroll.wav';y=np.concatenate(waves)
    sf.write(p,y,sr,subtype='PCM_16')
    segments=[dict(start=k*length/sr,end=(k+1)*length/sr,speaker=str(k)) for k in range(len(waves))]
    manifest=work/'manifest.jsonl';prior=work/'prior.json'
    write_jsonl(manifest,[dict(dataset='controlled',session='known_sources',recordings=[dict(recording='enroll',sample_rate=sr,channels=1,duration=len(y)/sr,audio_paths=[str(p)])])])
    save(prior,dict(dataset='controlled',session='known_sources',recording='enroll',conditioning='oracle',provenance='Isolated disjoint enrollment recording for each synthetic speaker',segments=segments))
    folder=work/'front'
    cmd=['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features','--manifest',str(manifest),'--dataset','controlled','--session','known_sources',
         '--recording','enroll','--prior',str(prior),'--output',str(folder),'--fbank-frame-shift-ms','10']
    with (work/'enroll.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    if read(folder/'metadata.json')['speakers']!=[str(i) for i in range(len(waves))]:raise ValueError('Different enrollment order')
    with np.load(folder/'features.npz') as z:return z['ivectors'].copy()


def load_model(profile):
    if profile=='noise':
        return repair.model_from_repair(read(repair.OUT/'summary.json'),repair.OUT,'cuda')
    if profile=='transfer':
        from baselines.mca_dcf_ds.repair_spatial_transfer import load_selected
        return load_selected()
    parent=repair.BASE/'selected.pt'
    if digest(parent)!=read(repair.BASE/'summary.json')['checkpoint_sha256']:raise ValueError('Invalid reference model')
    saved=torch.load(parent,map_location='cpu',mmap=True,weights_only=True)
    model=MCSeparator(channels=7,speakers=4,conformer_config=saved['conformer'])
    model.load_state_dict(saved['mc'],strict=True)
    return model.cuda().eval(),saved


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--profile',required=True,choices=['before','noise','transfer']);
    parser.add_argument('--single-block',action='store_true',help='Reproduce the original isolated-mask diagnostic')
    parser.add_argument('--legacy-stitch',action='store_true',help='Reproduce the archived activity-sorted overlap decoder')
    args=parser.parse_args()
    decoder='single_block' if args.single_block else ('native_stitched' if args.legacy_stitch else 'identity_stitched')
    out=(ROOT if args.single_block else ROOT/decoder)/args.profile;out.mkdir(parents=True,exist_ok=True)
    cfg=read(CFG);sr=cfg['sr']
    images,clips,noise,roster=fixture(cfg)
    if args.profile=='before':
        weight_files=[repair.BASE/'selected.pt']
    elif args.profile=='noise':
        weight_files=[repair.BASE/'selected.pt',repair.OUT/'noise.pt']
    else:
        weight_files=[repair.BASE.parent/'mca_spatial_repair'/'selected.pt']
    save(out/'protocol.json',dict(config_sha256=digest(CFG),fixture=roster,code=digest(__file__),profile=args.profile,
                                  decoder=decoder,
                                  decoder_code=digest('baselines/mca_dcf_ds/continuous_mc.py' if decoder=='identity_stitched' else 'experiments/notsofar_adapted_separation.py'),weights={str(p):digest(p) for p in weight_files}))
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.29)
    torch.manual_seed(2026)
    model,trained=load_model(args.profile)
    nsd,_=load_predecessor_nsd(PARENT);nsd.load_state_dict(trained['nsd'],strict=True);nsd=WindowedNSD(nsd).cuda().eval()
    with kaldiio.ReadHelper('ark:'+BANK) as reader:bank=np.stack([v for _,v in reader]).reshape(-1,100)
    native=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    stft=native.STFT(1024,256,window='hann',normalize=True).cuda()
    def spectrum(x):return torch.complex(*stft(torch.from_numpy(x.T.copy()).float().cuda()[None],cplx=True))
    a,b=round(sr*cfg['overlap_start_s']),round(sr*cfg['overlap_end_s'])
    rows=[];controls=[];results={}
    with tempfile.TemporaryDirectory(dir='/dev/shm') as name:
        tmp=Path(name);emb=enrollment(clips,tmp,sr)
        for count in cfg['counts']:
            speech=images[:count].sum(0);scale=np.std(speech[a:b,0])/np.std(noise[a:b,0])/10**(cfg['noise_snr_db']/20)
            mixture,_=pcm16(speech+noise*scale);working=tmp/str(count);working.mkdir()
            fb=native_fbank(working,mixture,[]);vec=bank[:4].copy();vec[:count]=emb[:count]
            prior=np.zeros((4,len(fb)),dtype=np.float32)
            for k in range(count):prior[k,k*140:(k+1)*140]=1
            with torch.inference_mode():
                features=torch.from_numpy(fb.T.copy())[None].cuda()
                activity=nsd(features,torch.from_numpy(vec)[None].cuda(),torch.from_numpy(prior)[None].cuda()).sigmoid()
                z=spectrum(mixture);pos=(512+256*np.arange(z.shape[-1]))//160
                posterior=activity.index_select(-1,torch.as_tensor(pos).cuda())
                predicted=model(z.permute(0,1,3,2),posterior)
                s=predicted['speech_masks'][0].cpu().numpy();ns=predicted['noise_mask'][0,None].cpu().numpy()
                true=spectrum(images[:count,:,0].T).abs()[0].cpu().numpy()
                known_noise=spectrum((noise[:,0:1]*scale)).abs()[0].cpu().numpy()
            x=z[0].cpu().numpy().astype(np.complex128)
            denom=np.maximum(np.abs(x[0]),1e-12)
            raw=mixture[a:b,0]
            native_cfg=dict(stft_frame=1024,stft_step=256,window_samples=204800,hop_samples=102400,local_slots=4,device='cuda')
            estimated_windows=[]
            for method,sm,nm,entries in [('estimated',s,ns,rows),('ideal_mask_control',np.clip(true/denom,0,1),np.clip(known_noise/denom,0,1),controls)]:
                if method=='estimated' and not args.single_block:
                    decode=legacy_separate if args.legacy_stitch else separate
                    estimates,estimated_windows,_=decode(mixture,activity[0,:count].cpu().numpy(),model,stft,native_cfg)
                    signals=estimates[:,a:b]
                else:
                    sep,_=beamform(x,sm.astype(float),nm.astype(float))
                    signals=invert_interior(sep,1024,256)[:,a-1024:b-1024]
                match=np.array([[si_sdr(target[a:b,0],est) for target in images[:count]] for est in signals[:count]])
                for k in range(count):
                    ref=images[k,a:b,0];baseline=si_sdr(ref,raw)
                    entries.append(dict(count=count,slot=k,raw=baseline,target=match[k,k],gain=match[k,k]-baseline,
                        best_reference=int(match[k].argmax()),abs_correlation=abs(float(np.corrcoef(ref,signals[k])[0,1])),
                        pairwise_scores=match[k].tolist(),unique_enrolled_waveforms=len({sig.tobytes() for sig in signals[:count]})))
            g=[r for r in rows if r['count']==count];gate=cfg['gate']
            if count==1:
                passed=g[0]['abs_correlation']>=gate['single_min_abs_correlation'] and g[0]['gain']>=gate['single_min_gain_db']
            else:
                passed=all(r['best_reference']==r['slot'] and r['gain']>0 and r['unique_enrolled_waveforms']==count for r in g) and np.mean([r['gain'] for r in g])>=gate['multi_min_mean_gain_db']
            results[str(count)]=dict(passed=bool(passed),inference_windows=estimated_windows,mean_gain_db=float(np.mean([r['gain'] for r in g])),correct_identities=sum(r['best_reference']==r['slot'] for r in g))
    pd.DataFrame(rows).to_csv(out/'sources.csv',index=False);pd.DataFrame(controls).to_csv(out/'downstream_control.csv',index=False)
    save(out/'summary.json',dict(profile=args.profile,conditions=results,passed=all(r['passed'] for r in results.values()),table=digest(out/'sources.csv'),control=digest(out/'downstream_control.csv'),protocol=digest(out/'protocol.json')))


if __name__=='__main__':
    main()
