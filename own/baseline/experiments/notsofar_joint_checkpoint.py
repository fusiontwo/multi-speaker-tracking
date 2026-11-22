"""Decode the jointly optimized seven-channel MC branch on the same real meeting timelines."""
import argparse
import importlib
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

from baselines.mca_dcf_ds.upstream import MCSeparator
from evaluation.io import digest,load_audio,read_jsonl,write_jsonl
from experiments.notsofar_adapted_separation import CFG,KD,SC,MANIFEST,OUT as EARLY,native_asr,read,separate
from scripts.serial_experiments import save


WEIGHTS=Path('results/metrics/mca_joint_original_crops')
OUT=Path('results/metrics/notsofar_joint_checkpoint')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('cohort',choices=['dev/scores','test/scores_first_pair'])
    cohort=parser.parse_args().cohort;split=cohort.split('/')[0];cfg=read(CFG)
    parent=EARLY/cohort/'summary.json';native=read(parent)
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==split}
    ck=WEIGHTS/'joint_final.pt';h=digest(ck);trained=read(WEIGHTS/'summary.json')
    if trained['checkpoint_sha256']!=h:raise ValueError('Changed jointly optimized MC')
    b=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
    rows=[];proof={}
    torch.manual_seed(cfg['seed']);torch.set_num_threads(2);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for key,checksum in sorted(native['receipts'].items()):
        old=EARLY/split/key;new=OUT/split/key;new.mkdir(parents=True,exist_ok=True)
        sig=dict(early=checksum,weight_sha256=h,driver=digest(__file__),common=digest('experiments/notsofar_adapted_separation.py'),
            scorer=digest('experiments/notsofar_joint_checkpoint_scores.py'),config=digest(CFG))
        if checksum!=digest(old/'complete.json'):raise ValueError('Changed earlier waveform/word study')
        if not (new/'complete.json').is_file():
            sid,device=key.split('/')
            recording=next(r for r in sessions[sid]['recordings'] if r['recording']==device)
            early=read(old/'complete.json')
            audio,sr=load_audio(recording)
            if sr!=16000 or list(map(digest,recording['audio_paths']))!=early['ordered_audio_sha256']:raise ValueError('Microphone ordering mismatch')
            posterior=KD/split/key/'adapted/posterior.npz'
            if digest(posterior)!=read(posterior.parent/'complete.json')['files']['posterior.npz']:raise ValueError('Changed adapted prior')
            with np.load(posterior) as z:p=z['probabilities'].copy()
            speakers=read(SC/split/key/'frontend_metadata.json')['speakers']
            torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
            mc=MCSeparator(channels=7,speakers=3,conformer_config=b['conformer']);mc.load_state_dict(b['mc']);mc.cuda().eval()
            f=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
            stft=f.STFT(1024,256,window='hann',normalize=True).cuda()
            torch.cuda.synchronize();model_start=time.perf_counter()-t;t=time.perf_counter()
            outputs,windows,error=separate(audio,p,mc,stft,cfg)
            torch.cuda.synchronize();seconds=time.perf_counter()-t;mc_peak=torch.cuda.max_memory_allocated()
            if windows!=read_jsonl(old/'windows.jsonl'):raise ValueError('Changed window or estimated slot selection')
            del mc,stft;torch.cuda.empty_cache()
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='joint_target_words_') as tmp:
                waves=[];streams=[]
                for i,(sp,y) in enumerate(zip(speakers,outputs,strict=True)):
                    wav=Path(tmp)/f'slot_{i}.wav';sf.write(wav,y,sr,subtype='FLOAT');waves.append(wav)
                    streams.append(dict(speaker=sp,slot=i,samples=len(y),sha256=digest(wav)))
                torch.cuda.reset_peak_memory_stats()
                words,asr_start,asr_time=native_asr(waves,speakers,new,sid+'_'+device,cfg)
                peak=max(mc_peak,torch.cuda.max_memory_allocated())
            write_jsonl(new/'words.jsonl',words);save(new/'streams.json',dict(streams=streams))
            subprocess.run(['.venv/bin/python','-m','experiments.notsofar_joint_checkpoint_scores',split,key],check=True)
            files=['words.jsonl','streams.json','turns.csv.gz','scores.json','unmatched_words.jsonl']
            files += [f'recognized_{i}.json' for i in range(len(speakers))]
            save(new/'complete.json',dict(inputs=sig,checksums={k:digest(new/k) for k in files},
                raw_roundtrip_max=error,window_selection_sha256=digest(old/'windows.jsonl'),source_duration=len(audio)/sr,
                mc_load_s=model_start,mc_separation_s=seconds,asr_load_s=asr_start,asr_per_stream_s=asr_time,
                peak_gpu_bytes=peak,source_channel_sha256=early['ordered_audio_sha256'],posterior_sha256=digest(posterior)))
        r=read(new/'complete.json')
        if r['inputs']!=sig or any(digest(new/k)!=hh for k,hh in r['checksums'].items()):raise ValueError('Invalid restart')
        proof[key]=digest(new/'complete.json');rows.append(dict(recording=key,**read(new/'scores.json')))
        print(key,rows[-1]['joint_errors'],flush=True)
    folder=OUT/cohort;folder.mkdir(parents=True,exist_ok=True)
    save(folder/'summary.json',dict(rows=rows,devices=len(rows),meetings=len({k.split('/')[0] for k in proof}),
        source_sha256=digest(parent),training_sha256=digest(WEIGHTS/'summary.json'),receipts=proof,
        scope='Same seven native channels, adapted activity, window selection and Whisper Large-v3. Six-update MC uses four attention heads. The twenty-epoch joint-trained MC uses eight heads from the cited predecessor paper, with twelve supervised training crops. The change combines training and architecture settings.'))


if __name__=='__main__':
    main()
