"""Pinned official 4-speaker SortFormer; unsupported counts explicitly stratified."""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf
import torch
from .common import ROOT,SR,dump,load_manifest,load_audio,safe_id,sha,progress
from .metrics import diarization

def run(args):
    from nemo.collections.asr.models import SortformerEncLabelModel
    from nemo.collections.asr.parts.utils.vad_utils import PostProcessingParams
    from .diar_experiment import assign_words,cp_scores
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=load_manifest('notsofar',args.split)
    if args.limit:rows=rows[:args.limit]
    checkpoint=ROOT/'models/sortformer/diar_streaming_sortformer_4spk-v2.1.nemo'
    torch.set_num_threads(2)
    model=SortformerEncLabelModel.restore_from(str(checkpoint),map_location=args.device,strict=True).eval().to(args.device)
    for key,value in dict(chunk_len=340,chunk_right_context=40,fifo_len=40,spkcache_update_period=300).items():
        setattr(model.sortformer_modules,key,value)
    dump(out/'protocol.json',dict(model='nvidia/diar_streaming_sortformer_4spk-v2.1',model_sha256=sha(checkpoint),
        receipt=json.loads((ROOT/'models/sortformer.receipt.json').read_text()),maximum_speakers=4,
        scope='All devices; N<=4 in-capacity, N>4 explicitly out-of-capacity stress cases; never truncate reference speakers',
        n_recordings=len(rows),within_capacity=sum(len({s['speaker'] for s in r['segments']})<=4 for r in rows),
        split=args.split,device=args.device,metric='0-ms collar, overlap included, exact interval DER',
        streaming=dict(chunk_len=340,chunk_right_context=40,fifo_len=40,spkcache_update_period=300),
        postprocessing_defaults=dataclasses.asdict(PostProcessingParams()),
        transcript='Existing baseline Whisper transcript only, no ASR rerun and no reference text input',
        known_count='No oracle count supplied to the model; fixed four output slots'))
    for r in rows:
        dest=out/safe_id(r['id']);result=dest/'result.json'
        if result.exists():continue
        x=load_audio(r,mono=True)[:,0]
        if args.seconds:
            x=x[:round(args.seconds*SR)]
            r=dict(r,segments=[dict(s,end=min(s['end'],len(x)/SR)) for s in r['segments'] if s['start']<len(x)/SR])
        dest.mkdir(parents=True,exist_ok=True);audio=dest/'input_mono.wav';sf.write(audio,x,SR,subtype='FLOAT')
        start=time.perf_counter()
        with torch.inference_mode():raw,probs=model.diarize(audio=[str(audio)],batch_size=1,num_workers=0,include_tensor_outputs=True,verbose=False)
        if args.device=='cuda':torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        if len(raw)!=1:raise RuntimeError('Expected one diarization output')
        hyp=[]
        for line in raw[0]:
            start_s,end_s,speaker=line.split()
            hyp.append(dict(start=float(start_s),end=float(end_s),speaker=speaker))
        scores=diarization(r['segments'],hyp,len(x)/SR);n=scores['n_reference_speakers']
        transcription=None
        if args.baseline:
            p=Path(args.baseline)/safe_id(r['id'])/'hypotheses.json'
            if not p.exists():raise RuntimeError(f'Missing common ASR baseline: {p}')
            transcript=json.loads(p.read_text())['asr'];transcription=assign_words(transcript['words'],hyp)
            scores.update(cp_scores(r,transcription))
        dump(dest/'hypotheses.json',dict(diarization=hyp,words=transcription,raw_lines=raw[0]))
        np.savez_compressed(dest/'activity.npz',probabilities=probs[0].detach().cpu().numpy())
        dump(result,dict(session=r['id'],cluster=r['metadata']['meeting_id'],split=args.split,metrics=scores,
            audio_seconds=len(x)/SR,seconds=seconds,rtf=seconds/(len(x)/SR),capacity=4,capacity_exceeded=n>4))
        progress('SortFormer',session=r['id'],der=scores['der'],capacity_exceeded=n>4)
    dump(out/'completion.json',dict(n_recordings=len(rows),status='completed'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--baseline')
    p.add_argument('--split',choices=['dev','test'],default='dev');p.add_argument('--limit',type=int)
    p.add_argument('--seconds',type=float);p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    run(p.parse_args())
