"""Frozen PATSE on recorded LOCATA targets and lexical scoring of independent synthetic targets."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from baselines.patse.supervised_inference import load_supervised
from baselines.patse.session_inference import extract_session
from baselines.patse.model import phases_from_geometry
from baselines.patse.training import configure
from evaluation.io import digest,read_jsonl
from evaluation.locata import table
from experiments.qualify_patse_room import COHORT, PILOT
from experiments.locata_recovery_analysis import shifted,estoi
from experiments.patse_target_validation import OUT as TRAIN,PLAN,SCRATCH,Renderer,read,fixed
from experiments.four_array_validation import ASR,words
from scripts.serial_experiments import save

OUT=TRAIN/'transfer'
def register():
    OUT.mkdir(exist_ok=True)
    from baselines.patse.simulated_dialogues import ROOT
    plan=read(PLAN);test=set(plan['rooms']['test'])
    cases=[]
    for s in read_jsonl(ROOT/'scenes.jsonl'):
        if s['session'] not in test:continue
        for slot,sp in enumerate(s['speakers']):
            ev=sp['events'];j=next(i for i,e in enumerate(ev) if e['samples']==e['used_samples'])
            e=ev[j];p=Path(e['path']);book=p.with_name('-'.join(p.stem.split('-')[:2])+'.trans.txt')
            line=next(l.split(' ',1)[1] for l in book.read_text().splitlines() if l.split(' ',1)[0]==p.stem)
            end=min(960000,ev[j+1]['start_sample'] if j+1<len(ev) else 960000,e['start_sample']+e['samples']+5600)
            cases.append(dict(room=s['session'],slot=slot,source=p.stem,target=sp['speaker'],source_sha256=e['sha256'],
                start=e['start_sample'],end=end,transcript=' '.join(words(line)),transcript_file_sha256=digest(book)))
    fixed(OUT/'protocol.json',dict(code=digest(__file__),rooms=digest(PLAN),cases=cases,asr=digest(ASR/'model.bin'),
        selection='Earliest untruncated source event for every target in all twelve multi-speaker rooms. Identical oracle event boundaries with up to 350 ms tail and given DOA. Independent of prediction. Large-v3-turbo CPU int8, beam5, English, temperature 0, no VAD/prompt.',
        locata='All 44 earlier registered static targets, original four channels, recorded global direction, same per-source alignment delay for paired eSTOI. 39 evaluation, 5 development.',locata_cohort=digest(COHORT),delay_table=digest(PILOT)))
    return cases

def extraction(model,x,mics,xyz):
    mics=torch.tensor(mics,dtype=torch.float32,device='cuda')[None]
    direction=torch.tensor(xyz,dtype=torch.float32,device='cuda')-mics.mean(1)
    direction=direction/torch.linalg.norm(direction,dim=1,keepdim=True)
    freq=torch.arange(model.win//2+1,device='cuda')*model.sample_rate/model.win
    phases=phases_from_geometry(mics.expand(len(direction),-1,-1),direction,freq,343.)
    y,_=extract_session(model,torch.from_numpy(x.copy()).cuda(),phases,seam_policy='midpoint_cut_with_zero_tail_padding')
    return y.cpu().numpy()

def infer(cases):
    import pandas as pd
    from experiments.figures import ci
    selection=read(TRAIN/'selected.json');weight=Path(selection['weight'])
    if digest(weight)!=selection['sha256']:raise ValueError('Weight changed')
    configure(2026);model,_=load_supervised(weight,'cuda')
    renderer=Renderer();(OUT/'audio').mkdir(exist_ok=True)
    for sid in renderer.plan['rooms']['test']:
        scene,x,_,_=renderer.get(sid)
        y=extraction(model,x,scene['microphones'],[s['xyz'] for s in scene['speakers']])
        for case in [c for c in cases if c['room']==sid]:
            sl=slice(case['start'],case['end'])
            np.savez(OUT/'audio'/f"{sid}_{case['slot']}.npz",raw=x[0,sl],target=y[case['slot'],sl],weight=digest(weight))
    old=pd.read_csv(PILOT,dtype={'speaker':str}).set_index(['session','speaker'])
    prior=pd.read_csv('results/metrics/baseline_qualification/patse/targets.csv',dtype={'speaker':str}).set_index(['session','speaker'])
    rows=[]
    for scene in read_jsonl(COHORT):
        path=Path(scene['recordings'][0]['audio_paths'][0])
        if digest(path)!=scene['audio_sha256']:raise ValueError('Changed real input')
        x,sr=sf.read(path,dtype='float32',always_2d=True);assert sr==48000 and x.shape[1]==12
        m=table(path.parent/'position_array_benchmark2.txt')[[f'mic{i}_{a}' for i in range(1,5) for a in 'xyz']].to_numpy().reshape(-1,4,3)
        np.testing.assert_allclose(m-m[0],0,atol=1e-9)
        sp=[];xyz=[]
        for src in sorted(path.parent.glob('position_source_*.txt')):
            pos=table(src)[list('xyz')].to_numpy();np.testing.assert_allclose(pos-pos[0],0,atol=1e-9)
            sp.append(src.stem.removeprefix('position_source_'));xyz.append(pos[0])
        y=extraction(model,resample_poly(x[:,:4],1,3,axis=0).T,m[0],xyz)
        for k,who in enumerate(sp):
            key=scene['session'],who;a=old.loc[key];b=prior.loc[key]
            dry,sr=sf.read(path.parent/f'audio_source_{who}.wav');assert sr==48000
            v=estoi(shifted(dry,int(a.delay_samples)),resample_poly(y[k],1,2))
            rows.append(dict(session=key[0],speaker=who,split=a['split'],raw=float(a.raw),room71=float(b.room71),selected=v,gain=v-float(a.raw),gain_vs_71=v-float(b.room71)))
    df=pd.DataFrame(rows);df.to_csv(OUT/'locata_targets.csv',index=False)
    assert len(df)==len(prior)==44 and not df.duplicated(['session','speaker']).any()
    summary={split:dict(recordings=g.session.nunique(),targets=len(g),**{k:list(ci(g,k,'session')) for k in ['raw','room71','selected','gain','gain_vs_71']}) for split,g in df.groupby('split')}
    save(OUT/'locata.json',dict(weights=digest(weight),cohort=digest(COHORT),results=summary,ledger=digest(OUT/'locata_targets.csv')))
    save(OUT/'waveforms.json',dict(weights=digest(weight),clips={p.name:digest(p) for p in sorted((OUT/'audio').glob('*.npz'))}))

def asr(cases):
    from faster_whisper import WhisperModel
    from meeteval.wer.wer.siso import siso_word_error_rate
    from dataclasses import asdict
    receipts=read(OUT/'waveforms.json');model=WhisperModel(str(ASR),device='cpu',cpu_threads=3,compute_type='int8',local_files_only=True)
    rows=[]
    for c in cases:
        f=OUT/'audio'/f"{c['room']}_{c['slot']}.npz"
        assert receipts['clips'][f.name]==digest(f)
        with np.load(f) as z:
            row=dict(**c)
            for action in ('raw','target'):
                t=time.perf_counter()
                seg,_=model.transcribe(z[action],language='en',beam_size=5,temperature=0.,condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
                hyp=' '.join(w for s in seg for w in words(s.text))
                row[action]=dict(hyp=hyp,score=asdict(siso_word_error_rate(c['transcript'],hyp)),asr_seconds=time.perf_counter()-t)
            rows.append(row)
    save(OUT/'asr_rows.json',rows)
    summary={}
    for a in ('raw','target'):
        counts={k:sum(r[a]['score'][k] for r in rows) for k in ['errors','length','insertions','deletions','substitutions']}
        summary[a]=dict(**counts,WER=counts['errors']/counts['length'])
    save(OUT/'asr.json',dict(crops=len(rows),rooms=len({r['room'] for r in rows}),protocol=digest(OUT/'protocol.json'),weights=receipts['weights'],scores=summary))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['register','infer','asr']);stage=ap.parse_args().stage
    cases=register()
    if stage=='infer':infer(cases)
    if stage=='asr':asr(cases)
