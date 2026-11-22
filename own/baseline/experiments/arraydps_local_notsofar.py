"""Close the real NOTSOFAR ArrayDPS evaluation on one previously marked overlap."""
import argparse
import csv
import dataclasses
import gzip
import json
from pathlib import Path
import subprocess
import time

from evaluation.io import digest, read_jsonl
from scripts.serial_experiments import save


ROOT=Path('results/metrics/arraydps_local_notsofar')
MANIFEST=Path('results/manifests/sessions.jsonl')
MATRIX=Path('results/recovery_oracle/notsofar_native_actions/test/scores_first_pair/initial_misses.csv.gz')


def register():
    import re
    from collections import defaultdict
    s=next(s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['session']=='MTG_32000')
    with gzip.open(MATRIX,'rt') as f:
        missed={r['utterance_id'] for r in csv.DictReader(f) if r['recording']=='mc_plaza_0'}
    for start in range(0,int(s['uem'][0][1])-3,4):
        end=start+4
        if end>s['uem'][0][1]:break
        turns=[u for u in s['utterances'] if u['start']<end and u['end']>start]
        if len({u['speaker'] for u in turns})!=2:continue
        ids=[u['utterance_id'] for u in turns if u['utterance_id'] in missed and start<=u['start']<u['end']<=end]
        if not ids or not any(min(end,a['end'],b['end'])-max(start,a['start'],b['start'])>=.1
            for a in turns for b in turns if a['speaker']!=b['speaker']):continue
        refs=defaultdict(list)
        for u in turns:
            for token,a,b in (u['word_timing'] or []):
                words=re.findall("[a-z0-9']+",re.sub('<[^>]+>',' ',token.lower()))
                if start<=(a+b)/2<end:
                    refs[u['speaker']].extend((a,w) for w in words)
        if len(refs)==2 and min(map(len,refs.values()))>=2:break
    else:raise ValueError('No prespecified eligible crop')
    if not ids or len(refs)!=2:raise ValueError('No eligible two-speaker reference')
    model_dir=Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
    value=dict(dataset='notsofar',session=s['session'],recording='mc_plaza_0',start=start,duration=4,channels=[0,1,2],
        speakers=2,count_source='oracle',seed=2026,recipe='official_code',steps=400,missed_turns=ids,trial=0,
        reference={k:' '.join(w for _,w in sorted(v,key=lambda q:q[0])) for k,v in refs.items()},
        selection='First eligible nonoverlapping four-second grid window of the existing first meeting/array in the recovery matrix. Two annotated identities with at least 0.1 s overlap, two lexical words apiece and one fully contained initial miss. Word midpoints inside window. Markup removed.',
        manifest_sha256=digest(MANIFEST),matrix_sha256=digest(MATRIX),driver_sha256=digest(__file__),
        model_dir=str(model_dir),asr_sha256=digest(model_dir/'model.bin'))
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/'case.json'
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Case registration changed')
    save(path,value)


def evaluate():
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf
    from faster_whisper import WhisperModel
    from meeteval.wer.wer.cp import cp_word_error_rate
    from experiments.arraydps_asr import normalize
    from evaluation.io import load_audio
    c=json.loads((ROOT/'case.json').read_text())
    if c['driver_sha256']!=digest(__file__) or c['manifest_sha256']!=digest(MANIFEST) or c['matrix_sha256']!=digest(MATRIX):
        raise ValueError('Changed preregistered input')
    runpath=ROOT/'separator/run.json'
    cmd=['.venv-gpu/bin/python','-m','baselines.arraydps.run','--dataset','notsofar','--session',c['session'],
         '--recording',c['recording'],'--start',str(c['start']),'--duration','4','--channels','0','1','2','--speakers','2',
         '--speaker-count-source','oracle','--recipe','official_code','--output',str(runpath.parent)]
    if not runpath.exists():
        save(ROOT/'command.json',cmd);subprocess.run(cmd,check=True)
    run=json.loads(runpath.read_text())
    if any(run[k]!=v for k,v in {'session':c['session'],'recording':c['recording'],'start':c['start'],'channels':[0,1,2],'steps':400,'recipe':'official_code'}.items()):raise ValueError('Separator protocol mismatch')
    s=next(s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['session']==c['session'])
    rec=next(r for r in s['recordings'] if r['recording']==c['recording'])
    raw,sr=load_audio(rec,c['start'],c['start']+4,[0])
    if sr!=16000 or len(raw)!=64000:raise ValueError('Native sample clock changed')
    streams={'raw':[resample_poly(resample_poly(raw[:,0],1,2),2,1)],'arraydps':[]};files={}
    for k in range(2):
        path=runpath.parent/f'trial0_reference_s{k}.wav'
        x,rate=sf.read(path,dtype='float32')
        if rate!=8000 or len(x)!=32000 or not np.isfinite(x).all():raise ValueError('Invalid output samples')
        streams['arraydps'].append(resample_poly(x,2,1));files[path.name]=digest(path)
    t=time.perf_counter()
    model=WhisperModel(c['model_dir'],device='cpu',compute_type='int8',cpu_threads=3,local_files_only=True)
    load_seconds=time.perf_counter()-t; measured={}
    for action,group in streams.items():
        t=time.perf_counter();hyp={}
        for k,x in enumerate(group):
            segments,_=model.transcribe(x,language='en',task='transcribe',beam_size=5,temperature=0.,
                                        condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
            hyp[str(k)]=' '.join(w for seg in segments for w in normalize(seg.text))
        elapsed=time.perf_counter()-t
        score=cp_word_error_rate(c['reference'],hyp)
        measured[action]=dict(hypotheses=hyp,cpwer=dataclasses.asdict(score),ASR_s=elapsed)
    save(ROOT/'summary.json',dict(outputs=measured,source_sha256=digest(ROOT/'case.json'),run_sha256=digest(runpath),
        waveform_sha256=files,seconds=4,ASR_model_load_s=load_seconds,sampler=run['measurements'][0],
        scope='One annotated real test crop, oracle count and crop boundaries. The reference transcript enters only scoring and eligibility. Same CPU recognizer and 8 kHz bandwidth for raw and separated streams. cpWER accounts for substitutions, insertions and deletions under optimal speaker assignment. No aligned clean source image. No population estimate.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','evaluate'])
    (register if parser.parse_args().command=='register' else evaluate)()
