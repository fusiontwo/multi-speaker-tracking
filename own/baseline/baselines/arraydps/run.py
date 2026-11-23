"""Official ArrayDPS-A sampler, anechoic EMA prior, on an explicit audio interval.

The numerical sampler and FCP are upstream. The unused, nonexistent FCP_V2
import is removed in a logged overlay. This adapter fixes the number of trials
before seeing GT, and reports both virtual sources and reference source images.
This is a cross-dataset run, not an SMS-WSJ reproduction.
"""
from pathlib import Path
import argparse,json,sys,time,hashlib,importlib.util,math,os
import numpy as np
import torch,yaml
from scipy.signal import resample_poly
from evaluation.io import load_audio,read_jsonl,digest
ROOT=Path(__file__).resolve().parents[2];VENDOR=ROOT/'vendor/arraydps';sys.path.insert(0,str(VENDOR))

def load_sampler_class(output):
    p=VENDOR/'src/sampler_spatial_v1_reverb_iva_8kHz.py';text=p.read_text()
    old='from src.FCP import FCP_V1, FCP_V2'
    if text.count(old)!=1:raise ValueError('Upstream import changed; review patch')
    patched=text.replace(old,'from src.FCP import FCP_V1')
    q=output/'sampler_compat.py';q.write_text(patched)
    (output/'compatibility_patch.json').write_text(json.dumps(dict(source=str(p),source_sha256=digest(p),patched_sha256=digest(q),
        change='Remove unused import of absent FCP_V2; all executed numerical code unchanged'),indent=2))
    spec=importlib.util.spec_from_file_location('arraydps_upstream_compat',q);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.Sampler

def configure_inference_prior(model, recipe, legacy_frozen_prior=False):
    """Match the public CLI parameter graph used in input-gradient guidance."""
    use_release_graph = recipe == 'official_code' and not legacy_frozen_prior
    model.train(use_release_graph)
    model.requires_grad_(use_release_graph)
    return use_release_graph

def main():
    from dotmap import DotMap
    p=argparse.ArgumentParser();p.add_argument('--manifest',default='results/manifests/sessions.jsonl');p.add_argument('--dataset',required=True);p.add_argument('--session',required=True);p.add_argument('--recording',required=True)
    p.add_argument('--start',type=float,required=True);p.add_argument('--duration',type=float,required=True);p.add_argument('--channels',type=int,nargs='+',default=[0,1,2]);p.add_argument('--speakers',type=int,required=True)
    p.add_argument('--speaker-count-source',choices=['oracle','estimated'],required=True);p.add_argument('--checkpoint',default='checkpoints/arraydps/model_ckpt.pt');p.add_argument('--steps',type=int,default=400);p.add_argument('--trials',type=int,default=1)
    p.add_argument('--start-trial',type=int,default=0,help='First fixed trial index; seed is base seed plus this index. Does not reuse or overwrite prior trials.')
    p.add_argument('--deterministic-backend',action='store_true',help='Use deterministic PyTorch/cuDNN algorithms and cuBLAS workspace :4096:8 for repeatable samples on the same hardware')
    p.add_argument('--legacy-frozen-prior', action='store_true', help='Replay the historical local frozen-parameter graph')
    p.add_argument('--recipe',choices=['official_code','paper_hyperparameter_ablation','paper_c2_qualified','independent_guidance_ablation'],default='official_code');p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=2026);a=p.parse_args()
    if a.steps!=400:raise ValueError('Use 400 steps for the faithful sampler; no shortened benchmark')
    if a.trials<=0 or a.start_trial<0:raise ValueError('Positive trial count and nonnegative first index required')
    if a.deterministic_backend:
        if torch.cuda.is_initialized() and os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
            raise RuntimeError('Deterministic ArrayDPS must configure cuBLAS before CUDA initialization')
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    if (Path(a.output)/'run.json').exists():raise FileExistsError('Completed run exists; use a new output directory')
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed)
    s=next(x for x in read_jsonl(a.manifest) if x['dataset']==a.dataset and x['session']==a.session);r=next(x for x in s['recordings'] if x['recording']==a.recording)
    if s['split']=='train':raise ValueError('Evaluation may not run on training set')
    t0=time.perf_counter();audio,sr=load_audio(r,a.start,a.start+a.duration,a.channels)
    divisor=math.gcd(sr,8000);audio=resample_poly(audio,8000//divisor,sr//divisor,axis=0).astype('float32')
    n=len(audio);padded=2**int(np.ceil(np.log2(n)));x=torch.from_numpy(audio.T)[None];x=torch.nn.functional.pad(x,(0,padded-n)).cuda()
    preprocessing=time.perf_counter()-t0
    args=DotMap(yaml.safe_load((VENDOR/'conf/conf_libritts_unet1d_attention_8k.yaml').read_text()))
    # separate.py defaults sigma_min to 1e-4 and never applies its --schurn option.
    # Therefore effective Schurn is YAML's 5, despite README's --schurn 30.
    sigma_min=1e-4 if a.recipe=='official_code' else 1e-6
    churn=5 if a.recipe=='official_code' else 30
    args.inference.T=400;args.inference.xi=2.;args.diffusion_parameters.sigma_data=.057;args.diffusion_parameters.sigma_min=sigma_min;args.diffusion_parameters.sigma_max=.8;args.diffusion_parameters.ro=10;args.diffusion_parameters.Schurn=churn
    from src.models.unet_wav import UNet1d
    from src.sde import VE_Sde_Elucidating
    Sampler=load_sampler_class(out)
    if a.recipe=='paper_c2_qualified':
        from baselines.arraydps.paper_sampler import sampler_class,RESOLUTIONS
        Sampler=sampler_class(Sampler)
        (out/'paper_resolutions.json').write_text(json.dumps(RESOLUTIONS,indent=2))
    elif a.recipe=='independent_guidance_ablation':
        from baselines.arraydps.guidance_ablation import sampler_class
        Sampler=sampler_class(Sampler)
        (out/'ablation.json').write_text(json.dumps(dict(
            control='paper_hyperparameter_ablation',
            change='Independent array/reference gradient normalization with external reference weight; original1e-6 denominator retained',
            unchanged=['SNR<20gate','step<200reference','i>=100FCPswitch','secondHeun uses i','IVA std-to.057 scaling','Schurn/401','original FCP and model'],
            source_sha256=digest(ROOT/'baselines/arraydps/guidance_ablation.py')),indent=2))
    t0=time.perf_counter();model=UNet1d(args.unet_wav,torch.device('cuda'))
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    keys=list(ckpt['model'])
    if len(keys)!=len(ckpt['ema_weights']):raise ValueError('EMA correspondence requires explicit review')
    state=dict(zip(keys,ckpt['ema_weights']));model.load_state_dict(state,strict=True);del ckpt,state
    model.cuda()
    release_graph=configure_inference_prior(model,a.recipe,a.legacy_frozen_prior)
    load_seconds=time.perf_counter()-t0
    hop=128 if a.recipe=='official_code' else 64
    sampler=Sampler(model,VE_Sde_Elucidating(args.diffusion_parameters,.057),args,xi=2.,order=2,n_fft=512,hop_length=hop,win_length=512,
        lambda_reg=.002,n_frames_past=13,n_frames_future=0,fcp_epsilon=.001,n_spks=a.speakers,n_ch=len(a.channels),
        use_warm_initialization=True,warm_initialization_rescale=a.recipe!='paper_c2_qualified',warm_initialization_sigma=.057,initialized_filter_step=100,
        ref_loss_weight=.3 if a.recipe=='official_code' else 1.3,ref_loss_snr_threshold=20,ref_loss_max_step=200)
    records=[]
    for trial in range(a.start_trial,a.start_trial+a.trials):
        torch.manual_seed(a.seed+trial);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t0=time.perf_counter()
        virtual=sampler.separate(x,a.speakers,torch.device('cuda'))
        # Upstream separate.py removes padding BEFORE the final FCP fit.
        virtual=virtual[...,:n]
        with torch.no_grad():_,images=sampler.spatialization(virtual.reshape(1,a.speakers,-1),x[...,:n])
        torch.cuda.synchronize();elapsed=time.perf_counter()-t0
        if not torch.isfinite(virtual).all() or not torch.isfinite(images).all():raise ValueError('Nonfinite separated outputs')
        import soundfile as sf
        for k in range(a.speakers):
            sf.write(out/f'trial{trial}_virtual_s{k}.wav',virtual.reshape(a.speakers,-1)[k,:n].detach().cpu().numpy(),8000,subtype='FLOAT')
            sf.write(out/f'trial{trial}_reference_s{k}.wav',images[0,k,0,:n].detach().cpu().numpy(),8000,subtype='FLOAT')
        recon=images[0,:,0,:n].sum(0);mix=x[0,0,:n]
        consistency=float(10*torch.log10(mix.square().sum()/((mix-recon).square().sum()+1e-12)))
        official_consistency=float(sampler.spatialization.calc_snr(mix,recon))
        records.append(dict(trial=trial,seed=a.seed+trial,sampling_and_postfilter_seconds=elapsed,RTF=(preprocessing+elapsed)/a.duration,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),mixture_reconstruction_snr_db=consistency,
            official_mixture_reconstruction_snr_db=official_consistency,
            SI_SDR=None,WER=None,recovery_success=None,note='Mixture reconstruction SNR is NOT target separation quality'))
        (out/'trial_metrics.json').write_text(json.dumps(records,indent=2))
    result=dict(status='completed_cross_dataset_inference_only',dataset=a.dataset,session=a.session,recording=a.recording,split=s['split'],
        start=a.start,duration=a.duration,channels=a.channels,num_sources=a.speakers,source_count_provenance=a.speaker_count_source,
        checkpoint_sha256=digest(a.checkpoint),checkpoint_bytes=Path(a.checkpoint).stat().st_size,checkpoint_source='https://uofi.box.com/shared/static/eent06t4b4hdkjf0vgjzsqw8defa3xbn.pt',
        upstream_commit='750ac2b7c75458f4ca5bad203dafda528f575e55',steps=400,trials=a.trials,trial_start=a.start_trial,recipe=a.recipe,hop_length=hop,
        adapter_version=3,prior_parameter_graph='release' if release_graph else 'legacy_frozen',deterministic_backend=a.deterministic_backend,sigma_min=sigma_min,Schurn=churn,final_filter_fit='unpadded signals',
        paper_resolution_file='paper_resolutions.json' if a.recipe=='paper_c2_qualified' else None,
        score_execution_counts=getattr(sampler,'execution_counts',None),
        preprocessing_seconds=preprocessing,model_load_seconds=load_seconds,measurements=records,
        deviations=['fixed trials avoid upstream GT-SDR stopping','explicit common resample to 8k','no clean reference score; missing time alignment',
            'effective upstream sigma_min1e-4,Schurn5,hop128,refweight0.3 differ from paper1e-6,30,64,1.3',
            'paper_hyperparameter_ablation is not a full Algorithm2 reimplementation',
            'unused FCP_V2 import removed in logged overlay'])
    (out/'run.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
