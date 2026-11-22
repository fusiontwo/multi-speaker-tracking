"""Run the organizer's native Whisper Large-v3 on unchanged reference channels."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from evaluation.io import digest,read_jsonl,write_jsonl
from scripts.notsofar_challenge_roster import MANIFEST,OUT as DEVICES
from scripts.notsofar_whisper_asset import CACHE,HASH
from scripts.serial_experiments import save

ROOT=Path('results/metrics/notsofar_native_whisper')
CHALLENGE=Path('vendor/notsofar_challenge').resolve()
WHISPER=Path('vendor/whisper').resolve()
YAML=CHALLENGE/'configs/inference/inference_v1.yaml'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],required=True);ap.add_argument('--first-pair',action='store_true')
    a=ap.parse_args()
    if a.first_pair and a.split!='test':raise ValueError('Pair prefix applies to test only')
    sys.path[:0]=[str(CHALLENGE),str(WHISPER),str(Path('.runtime/native_whisper').resolve())]
    from asr.asr import asr_inference,WhisperAsrCfg
    import whisper
    import importlib.metadata as metadata
    from whisper.tokenizer import get_tokenizer
    from whisper import triton_ops
    native_median=triton_ops.median_filter_cuda
    def compatible_median(*args):
        try:
            return native_median(*args)
        except AttributeError as error:
            if "Cannot set attribute 'src' directly" not in str(error):
                raise
            # The pinned release catches RuntimeError to select its exact torch.sort median.
            raise RuntimeError('Triton cannot compile the upstream median filter') from error
    if json.loads((CACHE/'ready.json').read_text())['weight_sha256']!=HASH or digest(CACHE/'large-v3.pt')!=HASH:
        raise ValueError('Original Whisper Large-v3 checkpoint required')
    cfg=WhisperAsrCfg(**yaml.safe_load(YAML.read_text())['asr'])
    if cfg.model_name!='large-v3':raise ValueError('Unexpected organizer ASR profile')
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==a.split}
    if a.split=='dev':
        # The same two validation meetings and same physical microphones as the established Kaldi control.
        roster=sorted(json.loads(Path('results/metrics/notsofar_timed_asr/dev/protocol.json').read_text())['devices'].items())
    else:
        dev=json.loads((ROOT/'dev/scores/summary.json').read_text())
        if dev['devices']!=2:raise ValueError('Development ASR/scorer check required')
        entries=json.loads((DEVICES/'roster.json').read_text())
        if digest(DEVICES/'roster.json')!=json.loads((DEVICES/'roster_complete.json').read_text())['roster_sha256']:
            raise ValueError('Unverified original challenge arrays')
        roster=sorted((r['session'],r['recording']) for r in entries)
    folder=ROOT/a.split;folder.mkdir(parents=True,exist_ok=True);p=folder/'protocol.json'
    version=subprocess.check_output(['git','-C',str(WHISPER),'rev-parse','HEAD'],text=True).strip()
    protocol=dict(roster=roster,split=a.split,seed=2026,model_sha256=HASH,whisper_commit=version,organizer_config_sha256=digest(YAML),
        organizer_asr_sha256=digest(CHALLENGE/'asr/asr.py'),source_sha256=digest(__file__),settings=asdict(cfg),
        torch=torch.__version__,triton=metadata.version('triton'),tiktoken=metadata.version('tiktoken'),more_itertools=metadata.version('more-itertools'),
        alignment='Use the upstream torch.sort median fallback when this Triton runtime rejects kernel.src assignment. Keep valid padded-tail word timestamps and count them in the receipt.',
        input='One pass over the entire original channel zero. No learned separation, GT time boundaries or reference transcripts enter recognition. Official organizer ASR function and published config. Dependency release is pinned to September 2024. One cached native CPU-loaded model moved to GPU; same original alignment heads and decoding.',
        scoring='Word timestamp attribution and organizer 5-second tcpWER. Only original dev references used to check the pipeline before applying to test.')
    protocol=json.loads(json.dumps(protocol))
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Changed native ASR registration')
    save(p,protocol)
    get_tokenizer(True,num_languages=100,language='en',task='transcribe')
    torch.set_num_threads(2);torch.manual_seed(2026);np.random.seed(2026)
    start=time.perf_counter()
    # Upstream verifies this file by reading >3 GB into memory. Hash it in blocks above and preserve named-model alignment heads.
    with patch.object(whisper,'_download',return_value=str(CACHE/'large-v3.pt')):
        model=whisper.load_model(cfg.model_name,device='cpu').to('cuda')
    torch.cuda.synchronize();load_seconds=time.perf_counter()-start
    seals={}
    selected=roster[:2] if a.first_pair else roster
    for sid,device in selected:
        rec=next(q for q in sessions[sid]['recordings'] if q['recording']==device)
        dst=folder/sid/device;dst.mkdir(parents=True,exist_ok=True)
        seal=dst/'complete.json'
        if not seal.exists():
            wav=Path(rec['audio_paths'][0]);arr=digest(wav)
            if a.split=='test' and arr!=next(z['input_sha256'][0] for z in entries if (z['session'],z['recording'])==(sid,device)):
                raise ValueError('Original test microphone changed')
            key=sid+'_'+device
            session=pd.Series(dict(meeting_id=sid,session_id=key,sep_wav_file_names=[str(wav)]))
            torch.manual_seed(2026);torch.cuda.manual_seed_all(2026);torch.cuda.reset_peak_memory_stats()
            begin=time.perf_counter()
            with patch.object(whisper,'load_model',return_value=model),patch.object(triton_ops,'median_filter_cuda',compatible_median):
                table=asr_inference(str(dst),session,cfg,False)
            torch.cuda.synchronize();elapsed=time.perf_counter()-begin
            words=[dict(word=str(word),start=float(lo),end=float(hi)) for timings in table.word_timing for word,lo,hi in timings]
            if any(not np.isfinite(w['end']) or not 0<=w['start']<=w['end'] for w in words):
                raise ValueError('Invalid native Whisper word timestamps')
            write_jsonl(dst/'ctm.jsonl',words)
            raw=dst/'asr'/key/cfg.model_name/'all_segments_df.pkl'
            save(seal,dict(session=sid,device=device,word_sha256=digest(dst/'ctm.jsonl'),input_sha256=arr,
                native_pkl_sha256=digest(raw),protocol_sha256=digest(p),words=len(words),source_seconds=rec['duration'],
                padded_tail_words=sum(w['end']>rec['duration']+.05 for w in words),
                seconds=elapsed,load_seconds_this_process=load_seconds,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
        rec_seal=json.loads(seal.read_text())
        if rec_seal['word_sha256']!=digest(dst/'ctm.jsonl') or rec_seal['protocol_sha256']!=digest(p):
            raise ValueError('Damaged aligned ASR output')
        seals[sid+'/'+device]=digest(seal)
        print(sid,device,len(seals),len(selected),flush=True)
    save(folder/('first_pair.json' if a.first_pair else 'inference_complete.json'),dict(devices=len(seals),receipts=seals,protocol_sha256=digest(p)))

if __name__=='__main__':main()
