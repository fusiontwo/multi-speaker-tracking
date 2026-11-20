"""Official NOTSOFAR Conformer CSS implementation on paired LibriCSS input."""
import argparse
import dataclasses
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from .common import ROOT,SR,load_manifest,load_audio,dump,safe_id,progress,normalize,fingerprint
from .models import AcousticModels

METHODS=['raw_mono','css_mono','css_mc_mvdr','css_mc_mask','duplicated_mono_mc','phase_perturbed_mc','magnitude_only_mc']

def score_transcripts(row,transcripts):
    import meeteval
    ref=meeteval.io.SegLST([dict(session_id=row['id'],speaker=s['speaker'],
        start_time=s['start'],end_time=s['end'],words=normalize(s['text'])) for s in row['segments']])
    hyp=meeteval.io.SegLST([dict(session_id=row['id'],speaker=str(k),start_time=w['start'],
        end_time=w['end'],words=normalize(w['word'])) for k,tr in enumerate(transcripts) for w in tr['words']
        if normalize(w['word'])])
    if not len(hyp):
        hyp=meeteval.io.SegLST([dict(session_id=row['id'],speaker='0',start_time=0.,end_time=0.,words='')])
    # Supplementary cross-dataset score, not the LibriCSS official asclite score.
    res=meeteval.wer.time_constrained_orc_wer(ref,hyp,collar=5)
    return dict(tcorcwer=dataclasses.asdict(res),normalizer='aslbench.common.normalize',
                scoring='meeteval 0.4.3 tcORC-WER, 5-second collar, utterance reference timing',
                official_libricss_score=False)

def run(args):
    from css.css import CssCfg,separate_and_stitch
    from css.helpers import load_css_model
    rows=load_manifest('libricss',args.split)
    if args.limit:rows=rows[:args.limit]
    methods=args.methods or METHODS
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    cfg=vars(args).copy();run_id=fingerprint(cfg)
    dump(out/'protocol.json',dict(**cfg,fingerprint=run_id,paired_input=True,
         status='development' if args.split=='dev' else 'fixed_protocol_evaluation',
         si_sdri=None,si_sdri_unavailable_reason='No sample-aligned microphone image targets',
         caveats=['NOTSOFAR pretrained SC/MC weights differ; not a pure information causal effect.',
                  'MVDR uses fixed trace-scaled diagonal loading 1e-6 and complex128 solves in every condition; numerical compatibility patch is saved.',
                  'CSS stream index is not a global speaker ID.',
                  'LibriCSS is a 7-channel replay corpus, not 16-channel physical data.']))
    models=AcousticModels(asr=True,embedding=False)
    separators={}
    for row in rows:
        original_duration=row['num_samples']/SR
        duration=min(original_duration,args.seconds) if args.seconds else original_duration
        if args.seconds:
            # Smoke runs never score partial reference utterances.
            row=dict(row,segments=[s for s in row['segments'] if s['end']<=duration])
        x=load_audio(row,end=duration)
        for method in methods:
            dest=out/safe_id(row['id'])/method;result=dest/'result.json'
            if result.exists():
                previous=json.loads(result.read_text())
                if previous.get('fingerprint')!=run_id:raise RuntimeError(f'Stale output, choose a new run: {dest}')
                continue
            progress('libricss',session=row['id'],method=method,event='start')
            torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
            if method=='raw_mono':streams=[x[:,0]]
            else:
                kind='sc' if method=='css_mono' else 'mc'
                if kind not in separators:
                    separators[kind]=load_css_model(ROOT/'models/css/css-models/notsofar/conformer1.0'/kind)[0].eval()
                inp=x[:,:1] if kind=='sc' else x.copy()
                if method=='duplicated_mono_mc':inp=np.repeat(x[:,:1],7,axis=1)
                if method=='phase_perturbed_mc':
                    # Preserve each channel's magnitude; independently rotate its spectrum.
                    rng=np.random.default_rng(20261116)
                    spec=np.fft.rfft(inp,axis=0)
                    phase=rng.uniform(-np.pi,np.pi,spec.shape);phase[:,0]=0;phase[0]=0;phase[-1]=0
                    inp=np.fft.irfft(spec*np.exp(1j*phase),n=len(inp),axis=0).astype(np.float32)
                if method=='magnitude_only_mc':
                    spec=np.fft.rfft(inp,axis=0)
                    inp=np.fft.irfft(abs(spec)*np.exp(1j*np.angle(spec[:,:1])),n=len(inp),axis=0).astype(np.float32)
                cc=CssCfg(show_progressbar=False,mc_mvdr=(method!='css_mc_mask'),mc_mask_floor_db=-np.inf if method=='css_mc_mask' else 0.)
                streams,_=separate_and_stitch(inp[None],separators[kind],SR,torch.device('cuda'),cc)
                streams=[np.asarray(y).ravel()[:len(x)] for y in streams]
            torch.cuda.synchronize();sep_seconds=time.perf_counter()-t
            dest.mkdir(parents=True,exist_ok=True)
            transcripts=[]
            for k,y in enumerate(streams):
                if not np.isfinite(y).all():raise RuntimeError('Nonfinite separated audio')
                sf.write(dest/f'stream{k}.wav',y,SR,subtype='FLOAT')
                transcripts.append(models.transcribe(y))
            dump(dest/'transcripts.json',transcripts)
            metrics=score_transcripts(row,transcripts)
            dump(result,dict(fingerprint=run_id,dataset='libricss',split=args.split,session=row['id'],
                 cluster=row['metadata']['session'],overlap_condition=row['metadata']['condition'],method=method,
                 audio_seconds=duration,separation_seconds=sep_seconds,asr_seconds=sum(t['seconds'] for t in transcripts),
                 rtf=(time.perf_counter()-t)/duration,peak_torch_cuda_bytes=torch.cuda.max_memory_allocated(),
                 peak_memory_note='PyTorch allocator only; process/GPU total is in resource trace',**metrics))
            progress('libricss',session=row['id'],method=method,event='done',wer=metrics['tcorcwer']['error_rate'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test'],default='dev')
    p.add_argument('--output',required=True);p.add_argument('--limit',type=int);p.add_argument('--seconds',type=float)
    p.add_argument('--methods',nargs='+',choices=METHODS)
    run(p.parse_args())
