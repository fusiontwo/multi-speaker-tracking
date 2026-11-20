"""Official LibriCSS supplied mini-session inputs, STM/GLM and SCTK scoring."""
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from .common import ROOT,SR,load_manifest,dump,sha,progress,normalize
from .models import AcousticModels

ORIGINAL=ROOT.parents[1]/'practice/datasets/libri_css'

def asclite(stm,words,out):
    out.mkdir(parents=True,exist_ok=True)
    identifier=next(l.split()[0] for l in stm.read_text().splitlines() if l and not l.startswith(';'))
    ctm=out/'hyp.ctm'
    lines=[]
    for w in sorted(words,key=lambda w:w['start']):
        tokens=normalize(w['word']).split()
        for i,token in enumerate(tokens):
            start=w['start']+(w['end']-w['start'])*i/len(tokens)
            duration=max(.001,(w['end']-w['start'])/len(tokens))
            lines.append(f'{identifier} 0 {start:.3f} {duration:.3f} {token} {w.get("probability",1):.6f}\n')
    ctm.write_text(''.join(lines))
    binaries=ORIGINAL/'external_tools/sctk/bin';glm=ORIGINAL/'scoring/en20040920.glm'
    env=os.environ.copy();env['PATH']=str(binaries)+':'+env.get('PATH','')
    for source,kind,destination,side in [(stm,'stm',out/'ref.normalized.stm','ref'),(ctm,'ctm',out/'hyp.normalized.ctm','hyp')]:
        with source.open('rb') as inp,destination.open('wb') as dest:
            cmd=[str(binaries/'csrfilt.sh'),'-i',kind,'-t',side,'-dh',str(glm)]
            r=subprocess.run(cmd,stdin=inp,stdout=dest,stderr=subprocess.PIPE,env=env,cwd=binaries,timeout=60)
        (out/f'normalize_{side}.stderr').write_bytes(r.stderr)
        if r.returncode:raise RuntimeError(f'SCTK normalization failed ({r.returncode})')
    cmd=[str(binaries/'asclite'),'-f','4','-O',str(out),'-h',str(out/'hyp.normalized.ctm'),'ctm','ASL',
         '-r',str(out/'ref.normalized.stm'),'stm','-adaptive-cost','-time-prune','400','-word-time-align','400',
         '-memory-limit','8','-difficulty-limit','8','-F','-D','-overlap-limit','8','-memory-compression','256',
         '-force-memory-compression','-o','sum','rsum','sgml']
    with (out/'asclite.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,timeout=600)
    dump(out/'score_command.json',dict(command=cmd,exit_code=r.returncode,reference_sha256=sha(stm),glm_sha256=sha(glm)))
    if r.returncode:raise RuntimeError(f'asclite failed: {out}')
    for path in out.glob('*.raw'):
        for line in path.read_text().splitlines():
            m=re.match(r'\|\s*Sum\s*\|\s*\d+\s+(\d+)\s*\|(.+)\|.+\|$',line.strip())
            if m:
                values=m.group(2).strip().split()
                if len(values)==6:
                    n=int(m.group(1));v=[int(x) for x in values]
                    return dict(n_words=n,correct=v[0],substitutions=v[1],deletions=v[2],insertions=v[3],errors=v[4],wer=v[4]/n if n else None)
    raise RuntimeError(f'No SCTK raw summary: {out}')

def run(args):
    from css.css import CssCfg,separate_and_stitch
    from css.helpers import load_css_model
    out=Path(args.output).resolve();rows=load_manifest('libricss',args.split)
    if args.limit:rows=rows[:args.limit]
    dump(out/('protocol_rescore.json' if args.rescore_only else 'protocol.json'),dict(dataset='LibriCSS',split=args.split,input='Official record/segments/segment_*.wav',
        metrics='Official STM, en20040920.glm, SCTK/asclite; overlap included, no reference transcript passed to ASR',
        frontend=['raw_mono','css_mono','css_mc_mvdr'],ASR='Whisper large-v3-turbo, beam5, word timestamps, Silero VAD',
        implementation_patch='Fixed 1e-6 trace-scaled MVDR diagonal loading, complex128 solve',
        ctm_preprocessing='Strip ASR punctuation, retain apostrophes/digits, split token intervals equally; original transcript preserved. Official STM/GLM unchanged. No reference-dependent number verbalization.',
        reference_root=str(ORIGINAL/'scoring/references'),n_recordings=len(rows)))
    models=AcousticModels(asr=True,embedding=False) if not args.rescore_only else None;separators={};count=0
    for r in rows:
        raw=Path(r['audio_files'][0]['path'])
        files=sorted(raw.parent.joinpath('segments').glob('segment_*.wav'),key=lambda p:int(p.stem.split('_')[-1]))
        if not files:raise RuntimeError(f'Official mini-session WAVs missing: {raw}')
        if args.segment_limit:files=files[:args.segment_limit]
        for path in files:
            x,sr=sf.read(path,dtype='float32',always_2d=True)
            if sr!=SR or x.shape[1]!=7:raise ValueError('Official 7ch/16kHz input expected')
            reference=ORIGINAL/'scoring/references'/r['id']/(path.stem+'.stm')
            for method in ['raw_mono','css_mono','css_mc_mvdr']:
                dest=out/r['id']/path.stem/method;result=dest/('result_v2.json' if args.rescore_only else 'result.json')
                if result.exists():continue
                transcripts=dest/'transcripts.json';separation_seconds=None
                if transcripts.exists():trans=json.loads(transcripts.read_text())
                else:
                    if args.rescore_only:raise RuntimeError(f'Missing transcripts for rescore: {transcripts}')
                    t=time.perf_counter()
                    if method=='raw_mono':streams=[x[:,0]]
                    else:
                        kind='sc' if method=='css_mono' else 'mc'
                        if kind not in separators:separators[kind]=load_css_model(ROOT/'models/css/css-models/notsofar/conformer1.0'/kind)[0].eval()
                        inp=x[:,:1] if kind=='sc' else x
                        streams,_=separate_and_stitch(inp[None],separators[kind],SR,torch.device('cuda'),CssCfg(show_progressbar=False))
                        streams=[np.asarray(y).ravel()[:len(x)] for y in streams]
                    torch.cuda.synchronize();separation_seconds=time.perf_counter()-t
                    trans=[models.transcribe(y) for y in streams];dump(transcripts,trans)
                    dump(dest/'cost.json',dict(separation_seconds=separation_seconds,asr_seconds=sum(s['seconds'] for s in trans)))
                scores=asclite(reference,[w for s in trans for w in s['words']],dest/('scoring_v2' if args.rescore_only else 'scoring'))
                cost=json.loads((dest/'cost.json').read_text())
                dump(result,dict(session=r['id'],cluster=r['metadata']['session'],condition=r['metadata']['condition'],segment=path.stem,
                     ctm_preprocessing='punctuation_stripped_v2',
                     method=method,split=args.split,input=str(path),input_sha256=sha(path),audio_seconds=len(x)/SR,**cost,**scores))
                count+=1;progress('LibriCSS_official',session=r['id'],segment=path.stem,method=method,wer=scores['wer'])
    dump(out/('rescore_completion.json' if args.rescore_only else 'completion.json'),dict(recordings=len(rows),new_results=count,status='completed'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test'],default='dev');p.add_argument('--output',required=True)
    p.add_argument('--limit',type=int);p.add_argument('--segment-limit',type=int);p.add_argument('--rescore-only',action='store_true');run(p.parse_args())
