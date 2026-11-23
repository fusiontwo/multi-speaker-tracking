"""Small Section E.1 geometry replication with known first-mic early+late references."""
import argparse
from contextlib import ExitStack
from itertools import permutations
import json
from pathlib import Path
from experiments.independent_paths import AUDIT
import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly
from scipy.spatial.transform import Rotation
from evaluation.io import digest
from evaluation.metrics import si_sdr

OUT=AUDIT/'arraydps'
RATE=8000
N=32000

def render(case):
    rng=np.random.default_rng(20261123+case)
    files=sorted(Path('data_external/four_model_patse_sources').glob('*.flac'))
    pairs=[]
    for f in rng.permutation(files):
        if sf.info(f).duration>=4 and all(f.name.split('-')[0]!=p.name.split('-')[0] for p in pairs):
            pairs.append(f)
        if len(pairs)==2:break
    room=np.array([rng.uniform(7.6,8.4),rng.uniform(5.6,6.4),3.])
    centre=np.array([rng.uniform(3.6,4.4),rng.uniform(2.6,3.4),1.5])
    theta=np.arange(0,6,2)*np.pi/3
    mics=centre+.1*Rotation.from_euler('xyz',rng.uniform(-.25,.25,3)).apply(np.column_stack([np.cos(theta),np.sin(theta),np.zeros(3)]))
    t60=rng.uniform(.2,.5);snr=rng.uniform(20,30)
    volume=np.prod(room);surface=2*(room[0]*room[1]+room[1]*room[2]+room[0]*room[2])
    refl=np.sqrt(1-.161*volume/(surface*t60))
    poles=rng.uniform(-np.pi,np.pi,2);ranges=rng.uniform(1,2,2)
    positions=centre+np.stack([np.cos(poles)*ranges,np.sin(poles)*ranges,np.zeros(2)],1)
    # Rectangular image-source construction. Truncate all paths at T60; fractional delay by linear interpolation.
    order=int(np.ceil(343*t60/min(room)))+2
    idx=np.stack(np.meshgrid(*([np.arange(-order,order+1)]*3),indexing='ij'),axis=-1).reshape(-1,3)
    attenuation=refl**np.abs(idx).sum(1)
    images=[]
    for f,src in zip(pairs,positions):
        dry,sr=sf.read(f);assert sr==16000
        dry=resample_poly(dry,1,2)[:N];dry=dry/(np.mean(dry**2)**.5)
        locations=2*np.floor_divide(idx+1,2)*room+np.where(idx%2==0,src,-src)
        outs=[]
        for mic in mics:
            distance=np.linalg.norm(locations-mic,axis=1)
            valid=distance<343*t60
            delay=distance[valid]/343*RATE
            n=delay.astype(int); frac=delay-n
            amp=attenuation[valid]/(4*np.pi*distance[valid])
            h=np.bincount(n,amp*(1-frac),minlength=int(t60*RATE)+2)+np.bincount(n+1,amp*frac,minlength=int(t60*RATE)+2)
            outs.append(fftconvolve(dry,h)[:N])
        images.append(outs)
    images=np.array(images);clean=images.sum(0)
    noise=rng.normal(size=clean.shape);noise*=np.sqrt(np.mean(clean**2)/np.mean(noise**2)*10**(-snr/10))
    mix=clean+noise
    gain=.7/np.abs(mix).max()
    dest=OUT/f'scene{case}';dest.mkdir(exist_ok=True,parents=True)
    sf.write(dest/'input.wav',(gain*mix).T,RATE,subtype='FLOAT')
    np.savez_compressed(dest/'truth.npz',ref=gain*images[:,0])
    (dest/'render.json').write_text(json.dumps(dict(room=room.tolist(),mic_xyz=mics.tolist(),sources=positions.tolist(),files={str(f):digest(f) for f in pairs},t60_nominal=t60,snr_db=snr,samples=N,gain=gain,channels_original=[0,2,4],seed=20261123+case),indent=2))
    return dict(dataset='independent-array',session=f'scene{case}',split='diagnostic',recordings=[dict(recording='ring',audio_paths=[str(dest/'input.wav')])])

def run(case,direct,probe=False,corrected=False):
    import torch
    from baselines.arraydps import run as adapter
    from src import FCP
    from importlib import import_module
    from hashlib import sha256
    dest=OUT/f'scene{case}'/('upstream' if direct else 'release_adapter' if corrected else 'adapter')
    rows=[]
    class ProbeComplete(Exception):
        pass
    # Observe the value returned by the release's guidance routine without altering its graph.
    def instrument(cls):
        original=cls.get_score_rec_guidance
        def score(self,x,y,t_i,step,G_conj=None):
            result=original(self,x,y,t_i,step,G_conj)
            if probe:
                def checksum(v):return sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
                record=dict(x=checksum(x),y=checksum(y),G=checksum(G_conj) if G_conj is not None else None,
                            t=float(t_i),score=checksum(result))
                (dest.parent/'adapter_probe.json').write_text(json.dumps(record,indent=2))
                raise ProbeComplete
            if step in (0,99,100,199,200,399):
                rows.append([int(step),sha256(result.detach().contiguous().cpu().numpy().tobytes()).hexdigest()])
            return result
        return type('ObservedSampler',(cls,),dict(get_score_rec_guidance=score))
    args=['audit','--manifest',str(OUT/'manifest.jsonl'),'--dataset','independent-array','--session',f'scene{case}','--recording','ring','--start','0','--duration','4','--speakers','2','--speaker-count-source','oracle','--channels','0','1','2','--deterministic-backend','--output',str(dest)]
    if not corrected:
        args.insert(1,'--legacy-frozen-prior')
    with ExitStack() as ctx:
        if probe:
            from tempfile import TemporaryDirectory
            args[-1]=ctx.enter_context(TemporaryDirectory(dir='/dev/shm',prefix='array-probe-'))
        ctx.enter_context(patch.object(sys,'argv',args))
        if direct:
            ctx.enter_context(patch.object(FCP,'FCP_V2',None,create=True))
            upstream=import_module('src.sampler_spatial_v1_reverb_iva_8kHz').Sampler
            factory=lambda out:upstream
        else:
            factory=adapter.load_sampler_class
        ctx.enter_context(patch.object(adapter,'load_sampler_class',lambda out:instrument(factory(out))))
        try:adapter.main()
        except ProbeComplete:return
    (dest/'intermediates.json').write_text(json.dumps(rows))

def score():
    import torch
    from experiments.method_audit_array import metrics,fit,FCP_V1,IVA
    from scipy.linalg import solve_toeplitz
    from scipy.signal import correlate
    def filter_sdr(ref,estimate):
        # Orthogonal projection onto all 512 causal, zero-extended shifts of ref.
        # The convolution tail participates in both the Gram matrix and error.
        n=len(ref)
        auto=correlate(ref,ref,method='fft')[n-1:n-1+512]
        cross=correlate(estimate,ref,method='fft')[n-1:n-1+512]
        h=solve_toeplitz(auto,cross)
        projection=fftconvolve(ref,h)
        error=np.pad(estimate,(0,511))-projection
        return float(10*np.log10((projection@projection)/(error@error)))
    torch.set_num_threads(2)
    rows=[]
    for dest in sorted(OUT.glob('scene*')):
        y=np.load(dest/'truth.npz')['ref'];mix,sr=sf.read(dest/'input.wav',dtype='float32')
        x=torch.from_numpy(mix.T.copy())[None]
        fcp=FCP_V1(n_fft=512,hop_length=128,win_length=512,lambda_reg=.002,n_frames_past=13,n_frames_future=0,fcp_epsilon=.001)
        iva=IVA(n_fft=2048,hop_length=256,win_length=2048,n_iter=100,n_src_iva=3,n_outs=2,proj_back_mic=0,model='gauss',use_tiss=True,blank_frequency_start=1025)
        torch.manual_seed(2026)
        warm=iva(torch.nn.functional.pad(x,(0,32768-N)))[...,:N]
        initial,basefit=fit(fcp,warm,x)
        def waves(folder,kind):return np.stack([sf.read(folder/f'trial0_{kind}_s{k}.wav')[0] for k in range(2)])
        legacy=waves(dest/'adapter','reference')
        final=waves(dest/'release_adapter','reference')
        if (dest/'upstream').exists():
            assert json.loads((dest/'upstream/intermediates.json').read_text())==json.loads((dest/'adapter/intermediates.json').read_text())
            assert len(json.loads((dest/'upstream/intermediates.json').read_text()))==11
            for kind in ('virtual','reference'):assert np.array_equal(waves(dest/'upstream',kind),waves(dest/'adapter',kind))
        virtual=waves(dest/'release_adapter','virtual')
        restored,postfit=fit(fcp,torch.from_numpy(virtual).float()[None],x)
        row=dict(scene=dest.name,initial_fit=basefit,final_fit=postfit,max_cpu_fcp_wave_error=float(np.max(np.abs(final-restored[:,0]))))
        for tag,est in [('mixture',np.stack([mix[:,0]]*2)),('iva',initial[:,0]),('posterior_legacy',legacy),('posterior',final)]:
            perm=max(permutations(range(2)),key=lambda p:sum(si_sdr(y[i],est[j]) for i,j in enumerate(p)))
            # BSS Eval permits a 512-tap distortion filter. Optimize the permutation
            # separately so that SDR and SI-SDR each use their own optimal assignment.
            matrix=np.array([[filter_sdr(r,e.astype(float)) for e in est] for r in y])
            bperm=max(permutations(range(2)),key=lambda p:sum(matrix[i,j] for i,j in enumerate(p)))
            row[tag]=dict(assignment=perm,scores=[metrics(y,i,est[j]) for i,j in enumerate(perm)],
                          bss_eval_assignment=bperm,bss_eval_sdr_db=[matrix[i,j].item() for i,j in enumerate(bperm)])
        rows.append(row)
    (OUT/'scores_v3.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['render','run','upstream','score','probe','corrected']);p.add_argument('case',nargs='?',default=0,type=int);a=p.parse_args()
    if a.mode=='render':
        scenes=[render(i) for i in range(3)]
        (OUT/'manifest.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in scenes))
    elif a.mode=='score':score()
    else:run(a.case,a.mode=='upstream',a.mode=='probe',a.mode=='corrected')
