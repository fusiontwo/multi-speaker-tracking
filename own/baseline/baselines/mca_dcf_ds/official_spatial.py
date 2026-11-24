"""Execute the author's released CHiME-8 spatial-refinement numerical modules.

This is the cited predecessor component, not trained MCA-DCF-DS. The adapter
returns individual windows: 45 s is not an integer number of 16 ms frames, so
it must never silently average arrays on an invented common frame grid.
"""
import argparse
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np
from evaluation.io import load_audio,read_jsonl,digest

ROOT=Path(__file__).resolve().parents[2]


def source_modules():
    source=ROOT/'vendor/cacgmm_refinement/gss_mask'
    overlay=ROOT/'results/vendor_compat/cacgmm_refinement/gss_mask'
    changes=[]
    for path in source.rglob('*.py'):
        relative=path.relative_to(source);target=overlay/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        original=path.read_text()
        if str(relative) in ('__init__.py','core/__init__.py'):
            content='# Package-only loader: numerical submodules are imported explicitly.\n'
        else:
            content=re.sub(r'\bnp\.int\b','int',original)
            content=re.sub(r'\bcp\.int\b','cp.int64',content)
            content=re.sub(r'\bxp\.int\b','xp.int64',content)
        target.write_text(content)
        if content!=original:
            changes.append(dict(file=str(relative),original_sha256=digest(path),overlay_sha256=digest(target)))
    sys.path.insert(0,str(overlay.parent))
    stft=importlib.import_module('gss_mask.core.stft_module').stft
    gss=importlib.import_module('gss_mask.core.gss').GSS
    wpe=importlib.import_module('gss_mask.core.wpe').WPE
    segment=importlib.import_module('gss_mask.utils.numpy_utils').segment_axis
    provenance=dict(repository='https://github.com/rywang99/cacgmm_refinement',
        commit=subprocess.check_output(['git','-C',str(source.parent),'rev-parse','HEAD'],text=True).strip(),
        compatibility_changes=changes,
        change_scope='package init excludes unused Lhotse imports; removed NumPy/CuPy integer aliases replaced; no numeric algorithm changes')
    return stft,gss,wpe,segment,provenance


def frequency_block_wpe(spectrum, width):
    import cupy as cp
    native = importlib.import_module("gss_mask.wpe.wpe")
    observed = spectrum.transpose(2, 0, 1)
    restored = observed.copy()
    for _ in range(3):
        # The upstream floor uses the maximum over every frequency in the window.
        inverse = native.get_power_inverse(restored, psd_context=0)
        for start in range(0, len(observed), width):
            bins = slice(start, start + width)
            delayed = native.build_y_tilde(observed[bins], taps=10, delay=2)
            weighted = delayed * inverse[bins, None, :]
            covariance = cp.matmul(weighted, native.hermite(delayed))
            cross = cp.matmul(weighted, native.hermite(observed[bins]))
            filt = native._stable_solve(covariance, cross)
            restored[bins] = observed[bins] - cp.matmul(native.hermite(filt), delayed)
    return restored.transpose(1, 2, 0)


def spatial_window(waveform,sample_activity,*,use_wpe=True,frequency_block=None):
    import cupy as cp
    stft,GSS,WPE,segment,provenance=source_modules()
    if waveform.ndim!=2 or waveform.shape[1]<2 or not np.isfinite(waveform).all():
        raise ValueError('Finite synchronized [sample,channel] multichannel waveform required')
    if sample_activity.ndim!=2 or sample_activity.shape[1]!=len(waveform) or sample_activity.dtype!=bool:
        raise ValueError('Boolean global-speaker x sample activity required')
    # Author Activity adds an always-active garbage class BEFORE zero-padding.
    activity=np.r_[sample_activity,np.ones((1,len(waveform)),bool)]
    padded=np.pad(activity,((0,0),(768,768)),mode='constant')
    activity_freq=segment(padded,length=1024,shift=256,end='pad').any(axis=-1)
    cp.cuda.Stream.null.synchronize();start=time.perf_counter()
    spectrum=stft(cp.asarray(waveform.T),size=1024,shift=256,fading=True)
    fit = GSS(iterations=20,iterations_post=1)
    if frequency_block is None:
        if use_wpe:spectrum=WPE(taps=10,delay=2,iterations=3,psd_context=0)(spectrum)
        masks=cp.asnumpy(fit(spectrum,activity_freq))
    else:
        if frequency_block < 1:
            raise ValueError("Positive number of frequency bins required")
        if use_wpe:
            spectrum = frequency_block_wpe(spectrum, frequency_block)
        masks = np.empty((len(activity), spectrum.shape[1], spectrum.shape[2]), dtype=np.float64)
        for start_bin in range(0, spectrum.shape[2], frequency_block):
            bins = slice(start_bin, start_bin + frequency_block)
            masks[..., bins] = cp.asnumpy(fit(spectrum[..., bins], activity_freq))
        provenance["frequency_block"] = frequency_block
    cp.cuda.Stream.null.synchronize();elapsed=time.perf_counter()-start
    if not np.isfinite(masks).all() or not np.allclose(masks.sum(0),1.,atol=1e-5):
        raise RuntimeError('Invalid posterior probabilities')
    return masks,dict(provenance,seconds=elapsed,stft_size=1024,stft_shift=256,
        stft_window='periodic Blackman',fading_samples_each_side=768,
        wpe=dict(enabled=use_wpe,taps=10,delay=2,iterations=3,psd_context=0),
        cACGMM=dict(iterations=20,iterations_post=1,weight_constant_axis=[-1],
                    eigenvalue_floor=1e-10,source_activity_mask_during_EM=True,
                    source_activity_mask_during_final_prediction=False),
        cupy=cp.__version__,allocator_pool_bytes_at_end=cp.get_default_memory_pool().total_bytes(),
        peak_gpu_memory_bytes=None,memory_note='CuPy pool at end is not peak device memory')


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',default='results/manifests/sessions.jsonl')
    p.add_argument('--dataset',required=True);p.add_argument('--session',required=True)
    p.add_argument('--recording',required=True);p.add_argument('--activity',required=True,
        help='JSON with segments speaker/start/end; estimated or explicit oracle activity, never inferred from filename')
    p.add_argument('--conditioning',choices=['oracle','estimated'],required=True)
    p.add_argument('--start',type=float,default=0);p.add_argument('--end',type=float,required=True)
    p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args();np.random.seed(a.seed)
    import cupy as cp
    cp.random.seed(a.seed)
    s=next(s for s in read_jsonl(a.manifest) if s['dataset']==a.dataset and s['session']==a.session)
    r=next(r for r in s['recordings'] if r['recording']==a.recording)
    annotations=json.loads(Path(a.activity).read_text());speakers=sorted({str(x['speaker']) for x in annotations['segments']})
    if not speakers or a.end<=a.start:raise ValueError('No speakers or invalid interval')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);windows=[]
    start=a.start
    while start<a.end:
        end=min(start+90.,a.end);wave,sr=load_audio(r,start,end)
        if sr!=16000:raise ValueError('The author recipe requires 16 kHz; no implicit resampling')
        activity=np.zeros((len(speakers),len(wave)),bool)
        for u in annotations['segments']:
            lo=max(0,round((u['start']-start)*sr));hi=min(len(wave),round((u['end']-start)*sr))
            if hi>lo:activity[speakers.index(str(u['speaker'])),lo:hi]=True
        masks,info=spatial_window(wave,activity)
        path=out/f'window_{len(windows):03d}.npz'
        # Explicit support intervals: first frame starts 768 samples before input.
        supports=start+(np.arange(masks.shape[1])*256-768)/sr
        np.savez_compressed(path,masks=masks,frame_support_start=supports,frame_support_end=supports+1024/sr)
        windows.append(dict(start=start,end=end,shape=list(masks.shape),path=str(path),sha256=digest(path),**info))
        if end==a.end:break
        start+=45.
    result=dict(status='author_CHiME8_spatial_refinement_component_only',dataset=a.dataset,session=a.session,
        recording=a.recording,conditioning=a.conditioning,speakers=speakers,seed=a.seed,
        activity_sha256=digest(a.activity),manifest_sha256=digest(a.manifest),windows=windows,
        performance_metrics=None,not_completed=['SI-SSD speaker embedding reclustering','window-to-session VAD stitching',
        'MC joint-model training','session adaptation and KD training','MCA-DCF-DS benchmark'])
    (out/'run.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
