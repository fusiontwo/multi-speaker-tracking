"""Decode true seven-channel meetings with the estimated adaptive NSD and the trained MC branch."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from baselines.mca_dcf_ds.author_mvdr import beamform, SOURCE as MVDR
from baselines.mca_dcf_ds.upstream import MCSeparator
from evaluation.io import digest, load_audio, read_jsonl, write_jsonl
from experiments.notsofar_native_whisper import CHALLENGE, WHISPER, YAML
from scripts.notsofar_whisper_asset import CACHE, HASH
from scripts.serial_experiments import save

M = Path('results/metrics')
OUT = M/'notsofar_adapted_separation'
KD = M/'notsofar_device_adaptation'
SC = M/'notsofar_challenge_sc_nsd'
PILOT = M/'mca_original_simulation'
CFG = Path('configs/notsofar_adapted_separation.json')
MANIFEST = Path('results/manifests/sessions.jsonl')


def read(p):
    return json.loads(p.read_text())


def invert_interior(spectra, n_fft, hop):
    # Periodic analysis Hann, reconstruction normalization only on the common interior.
    window = np.hanning(n_fft+1)[:-1]
    frames = np.fft.irfft(spectra.transpose(0,2,1), n=n_fft, axis=-1)
    n = (frames.shape[1]-1)*hop+n_fft
    wave = np.zeros((len(frames),n))
    den = np.zeros(n)
    for i in range(frames.shape[1]):
        sl = slice(i*hop,i*hop+n_fft)
        wave[:,sl] += frames[:,i,:]*window
        den[sl] += window**2
    return wave[:,n_fft:-n_fft]/den[n_fft:-n_fft]


def separate(audio, probabilities, model, stft, cfg):
    length, channels = audio.shape
    n_fft, step = cfg['stft_frame'], cfg['stft_step']
    width, hop = cfg['window_samples'], cfg['hop_samples']
    speakers = len(probabilities)
    if channels != 7 or not speakers or abs(probabilities.shape[1]*160-length)>640:
        raise ValueError('Different clocks or missing physical array')
    total = np.zeros((speakers,length),np.float32)
    counts = np.zeros((speakers,length),np.uint8)
    clocks = np.zeros(length,np.uint8)
    windows = []
    max_raw = 0.
    for start in range(-n_fft,length-n_fft,hop):
        block = np.zeros((width,7),dtype=np.float32)
        lo,hi=max(0,start),min(length,start+width)
        block[lo-start:hi-start]=audio[lo:hi]
        with torch.inference_mode():
            tensor = torch.from_numpy(block.T.copy()).to(cfg['device'])[None]
            z = torch.complex(*stft(tensor,cplx=True))
            centers = start + n_fft//2 + np.arange(z.shape[-1])*step
            p = np.zeros((speakers,len(centers)),np.float32)
            valid = (centers>=0)&(centers<length)
            # Last native FBANK center precedes the last few samples. Hold the final decision to the edge.
            p[:,valid]=probabilities[:,np.minimum(centers[valid]//160,probabilities.shape[1]-1)]
            slots = np.argsort(-p.sum(1),kind='stable')[:cfg['local_slots']]
            activity = np.zeros((cfg['local_slots'],len(centers)),np.float32)
            activity[:len(slots)] = p[slots]
            masks = model(z.permute(0,1,3,2),torch.from_numpy(activity).to(cfg['device'])[None])
            native=z[0].cpu().numpy().astype(np.complex128)
            y,_=beamform(native,masks['speech_masks'][0].cpu().numpy().astype(np.float64),
                         masks['noise_mask'][0,None].cpu().numpy().astype(np.float64))
        restored = invert_interior(np.concatenate([native[:1],y[:len(slots)]]),n_fft,step)
        first = start+n_fft
        stop = min(length,first+restored.shape[1])
        size = stop-first
        if size<=0:continue
        err=float(np.max(np.abs(restored[0,:size]-audio[first:stop,0])))
        if err>2e-5:raise ValueError(f'Native waveform clock or synthesis mismatch {err}')
        max_raw=max(max_raw,err)
        for i,slot in enumerate(slots):
            total[slot,first:stop]+=restored[i+1,:size]
            counts[slot,first:stop]+=1
        clocks[first:stop]+=1
        windows.append(dict(start_sample=start,valid_start=first,valid_end=stop,slots=slots.tolist()))
    if not clocks.min() or not np.isfinite(total).all():raise ValueError('Separation lost waveform coverage')
    np.divide(total,counts,out=total,where=counts>0)
    return total,windows,max_raw


def native_asr(files, speakers, d, sid, cfg):
    sys.path[:0]=[str(CHALLENGE),str(WHISPER),str(Path('.runtime/native_whisper').resolve())]
    import whisper
    from whisper import triton_ops
    from asr.asr import asr_inference, WhisperAsrCfg
    orig=triton_ops.median_filter_cuda
    def median(*args):
        try:
            return orig(*args)
        except AttributeError as e:
            if "Cannot set attribute 'src' directly" not in str(e):raise
            raise RuntimeError('Use the original torch.sort median') from e
    opts=WhisperAsrCfg(**yaml.safe_load(YAML.read_text())['asr'])
    if opts.model_name!='large-v3' or digest(CACHE/'large-v3.pt')!=HASH:raise ValueError('Different recognizer')
    t=time.perf_counter()
    with patch.object(whisper,'_download',return_value=str(CACHE/'large-v3.pt')):
        model=whisper.load_model(opts.model_name,device='cpu').to(cfg['device'])
    torch.cuda.synchronize();loaded=time.perf_counter()-t
    items=[];times=[]
    with patch.object(whisper,'load_model',return_value=model),patch.object(triton_ops,'median_filter_cuda',median):
        for i,(speaker,path) in enumerate(zip(speakers,files,strict=True)):
            # One cached model, one independent output receipt per complete stream.
            tag=f'{sid}_slot{i}';dest=d/f'recognized_{i}.json'
            if dest.exists():
                r=read(dest)
                if r['wav_sha256']!=digest(path) or r['source_sha256']!=digest(__file__):
                    raise ValueError('Changed stream at ASR restart')
                items.extend(r['words']);times.append(r['seconds']);continue
            session=pd.Series(dict(meeting_id=sid.split('_mc_')[0],session_id=tag,sep_wav_file_names=[str(path)]))
            torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
            t=time.perf_counter()
            try:
                table=asr_inference(str(d),session,opts,False)
            except ValueError as e:
                # The organizer uses pd.concat([]) when every input for this call returned no segments.
                if str(e)!='No objects to concatenate':raise
                table=pd.DataFrame(columns=['word_timing'])
            torch.cuda.synchronize();elapsed=time.perf_counter()-t
            rr=[dict(word=str(w),start=float(a),end=float(b),speaker=speaker)
                for row in table.word_timing for w,a,b in row]
            if any(not np.isfinite(w['end']) or not 0<=w['start']<=w['end'] for w in rr):raise ValueError('Invalid word time')
            pkl=d/'asr'/tag/opts.model_name/'all_segments_df.pkl'
            save(dest,dict(wav_sha256=digest(path),words=rr,seconds=elapsed,
                           native_pkl_sha256=digest(pkl) if pkl.exists() else None,source_sha256=digest(__file__)))
            times.append(elapsed);items.extend(rr)
    return items,loaded,times


def process(session, dev, expected, retain):
    split=session['split'];sid=session['session'];key=sid+'/'+dev
    d=OUT/split/key;d.mkdir(parents=True,exist_ok=True)
    kd=KD/split/key/'adapted';prior=SC/split/key
    cfg=read(CFG)
    if digest(kd/'complete.json')!=expected:raise ValueError('Adaptation receipt mismatch')
    trained=read(kd/'complete.json')
    if not trained['epochs']:return dict(status='excluded',reason=trained['status'])
    ck=PILOT/'separator.pt'
    if read(PILOT/'summary.json')['checkpoint_sha256']!=digest(ck):raise ValueError('Different trained separator')
    src=dict(source=digest(__file__),scorer=digest('experiments/notsofar_separated_words.py'),config=digest(CFG),adapted=expected,separator=digest(ck),MVDR=digest(MVDR),
             asr=HASH,asr_source=digest(CHALLENGE/'asr/asr.py'),asr_config=digest(YAML))
    done=d/'complete.json'
    if done.is_file():
        v=read(done)
        if v['inputs']!=src or any(digest(d/n)!=h for n,h in v['files'].items()):raise ValueError('Changed separation result')
        return v
    rec=next(r for r in session['recordings'] if r['recording']==dev)
    audio_hash=[digest(p) for p in rec['audio_paths']]
    if audio_hash!=read(kd.parent/'synthesis/complete.json')['inputs']['channels']:raise ValueError('Source channel order changed')
    if digest(kd/'posterior.npz')!=trained['files']['posterior.npz']:raise ValueError('Adapted posteriors changed')
    speakers=read(prior/'frontend_metadata.json')['speakers']
    audio,sr=load_audio(rec)
    with np.load(kd/'posterior.npz') as z:
        p=z['probabilities'].copy()
    if len(p)!=len(speakers) or sr!=16000:raise ValueError('Source/slot mismatch')
    torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed']);torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    t=time.perf_counter()
    model=MCSeparator(channels=7,speakers=3)
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'],strict=True)
    model.to(cfg['device']).eval()
    f=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    stft=f.STFT(1024,256,window='hann',normalize=True).to(cfg['device'])
    torch.cuda.synchronize();model_load=time.perf_counter()-t
    torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
    outputs,windows,max_err=separate(audio,p,model,stft,cfg)
    torch.cuda.synchronize();sep=time.perf_counter()-t;sep_peak=torch.cuda.max_memory_allocated()
    del model,stft;torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='mc_beamformer_') as tmp:
        location=d if retain else Path(tmp)
        names=[location/f'speaker_slot_{i}.wav' for i in range(len(outputs))]
        for name,wav in zip(names,outputs,strict=True):
            sf.write(name,wav,sr,subtype='FLOAT')
        write_jsonl(d/'windows.jsonl',windows)
        streams=[dict(slot=i,estimated_identity=id_,waveform_sha256=digest(n),samples=len(w),
                      peak=float(abs(w).max()),samples_above_pcm16=int((abs(w)>1).sum()))
                 for i,(id_,n,w) in enumerate(zip(speakers,names,outputs,strict=True))]
        torch.cuda.reset_peak_memory_stats()
        words,load,asr=native_asr(names,speakers,d,sid+'_'+dev,cfg)
        asr_peak=torch.cuda.max_memory_allocated()
    write_jsonl(d/'words.jsonl',words);save(d/'streams.json',dict(streams=streams))
    subprocess.run(['.venv/bin/python','-m','experiments.notsofar_separated_words',split,key],check=True)
    all_files=['words.jsonl','streams.json','windows.jsonl','scores.json','turn_word_transitions.csv','unmatched_words.jsonl']
    all_files += [f'recognized_{i}.json' for i in range(len(speakers))]
    if retain:all_files += [f'speaker_slot_{i}.wav' for i in range(len(speakers))]
    result=dict(status='scored',session=sid,device=dev,inputs=src,ordered_audio_sha256=audio_hash,
        files={n:digest(d/n) for n in all_files},retained_audio=retain,source_seconds=len(audio)/sr,
        windows=len(windows),streams=len(speakers),max_raw_roundtrip_error=max_err,model_load_s=model_load,
        separator_seconds=sep,separator_peak_bytes=sep_peak,ASR_load_s=load,ASR_stream_seconds=asr,ASR_peak_bytes=asr_peak)
    save(done,result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('cohort',choices=['dev/scores','test/scores_first_pair','test/scores'])
    cohort=parser.parse_args().cohort;split=cohort.split('/')[0]
    if split=='test' and not (OUT/'dev/scores/summary.json').is_file():raise ValueError('Development run required')
    source=KD/cohort/'KD.json';roster=read(source)['receipts']
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==split}
    rows=[];exclude={};rr={}
    for i,(key,h) in enumerate(sorted(roster.items())):
        sid,dev=key.split('/')
        v=process(sessions[sid],dev,h,i<2)
        if v['status']=='excluded':exclude[key]=v['reason'];continue
        folder=OUT/split/key
        rr[key]=digest(folder/'complete.json')
        rows.append(dict(**read(folder/'scores.json'),processing_s=v['separator_seconds']+sum(v['ASR_stream_seconds']),
                         source_s=v['source_seconds'],peak_bytes=max(v['ASR_peak_bytes'],v['separator_peak_bytes'])))
        print(key,rows[-1]['enhanced_errors'],flush=True)
    folder=OUT/cohort;folder.mkdir(exist_ok=True,parents=True)
    save(folder/'summary.json',dict(cohort=cohort,receipts=rr,excluded=exclude,rows=rows,
        source_sha256=digest(source),config_sha256=digest(CFG),scope=read(CFG)['limits']))


if __name__=='__main__':
    main()
