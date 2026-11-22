"""Align a real damaged turn, its microphone/beamformed waveforms, and recognized words."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import stft
import soundfile as sf

from evaluation.io import digest, read_jsonl
from experiments.figures import plt, save as save_figure
from experiments.notsofar_separation_damage import read, ROOT, METRICS as M
from experiments.notsofar_word_attribution import assign_words, timed_reference
from scripts.serial_experiments import save


def main():
    parser=argparse.ArgumentParser();parser.add_argument('cohort',choices=['dev/scores','test/scores_first_pair'])
    cohort=parser.parse_args().cohort;split=cohort.split('/')[0]
    parent=ROOT/cohort/'summary.json';sources=read(parent)['receipts'];candidates=[]
    out=Path('results/failure_analysis/notsofar_separated_words')/cohort
    out.mkdir(parents=True,exist_ok=True)
    for key,h in sources.items():
        run=ROOT/split/key;receipt=read(run/'complete.json')
        if digest(run/'complete.json')!=h:raise ValueError('Different device receipt')
        if not receipt['retained_audio']:continue
        rows=pd.read_csv(run/'turn_word_transitions.csv')
        idmap=read(M/'notsofar_challenge_sc_nsd'/split/key/'metrics.json')['SC_initialized_NSD']['mapping']
        streams=read(run/'streams.json')['streams']
        for w in rows[rows.lexically_damaged].itertuples():
            for stream in streams:
                sp=stream['estimated_identity']
                if idmap.get(sp)==w.speaker:candidates.append((key,w.start,w.utterance_id,w,stream))
    if not candidates:
        save(out/'case.json',dict(status='no eligible damage',source_sha256=digest(parent)));return
    key,_,_,turn,stream=min(candidates,key=lambda c:c[:3]);run=ROOT/split/key;sid,device=key.split('/')
    s=next(s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']==split and s['session']==sid)
    rec=next(r for r in s['recordings'] if r['recording']==device)
    raw=Path(rec['audio_paths'][0]);enh=run/f"speaker_slot_{stream['slot']}.wav"
    if digest(enh)!=stream['waveform_sha256'] or digest(raw)!=read(run/'complete.json')['ordered_audio_sha256'][0]:raise ValueError('Changed signal')
    sr=sf.info(raw).samplerate;lo=max(0,turn.start-.6);hi=min(rec['duration'],turn.end+.6,lo+10)
    first,last=round(lo*sr),round(hi*sr);lo,hi=first/sr,last/sr
    w=np.stack([sf.read(p,start=first,stop=last,dtype='float32')[0] for p in [raw,enh]])
    f,t,z=stft(w,fs=sr,nperseg=256,noverlap=128,boundary=None,padded=False,axis=-1)
    mask=f<=4000;db=20*np.log10(np.maximum(abs(z[:,mask]),1e-7))
    profiles=read(M/'notsofar_device_adaptation'/split/key/'adapted/profiles.json')['after']
    orig=[dict(words=r['word'],start_time=r['start'],end_time=r['end'],speaker='mix',session_id=sid)
          for r in read_jsonl(M/'notsofar_native_whisper'/split/key/'ctm.jsonl')]
    assigned=assign_words(orig,profiles);speaker=stream['estimated_identity']
    words=read_jsonl(run/'words.jsonl')
    ann=timed_reference(s);rows=[]
    def add(track,a,b,label):
        if a<=hi and b>=lo:rows.append(dict(track=track,start=a,end=b,label=label))
    for v in s['utterances']:
        if v['speaker']==turn.speaker:add('Reference activity',v['start'],v['end'],v['speaker'])
    for v in profiles:
        if v['speaker']==speaker:add('Adapted NSD',v['start'],v['end'],speaker)
    for v in ann:
        if v['speaker']==turn.speaker:add('Reference words',v['start_time'],v['end_time'],v['words'])
    for v in assigned:
        if v['speaker']==speaker:add('Raw ASR',v['start_time'],v['end_time'],v['words'])
    for v in words:
        if v['speaker']==speaker:add('Separated ASR',v['start'],v['end'],v['word'])
    table=pd.DataFrame(rows);fig,axes=plt.subplots(5,1,figsize=(7,5.15),sharex=True,
        gridspec_kw={'height_ratios':[.48,1,.48,1,1.15]},layout='constrained')
    colors=['#475b72','#a24e32'];times=lo+np.arange(w.shape[1])/sr
    vmax=abs(w).max()*1.1
    for i,(audio,dbm,lab) in enumerate(zip(w,db,['Raw mic.','Target output'],strict=True)):
        a,b=axes[2*i:2*i+2]
        groups=np.array_split(np.arange(len(audio)),min(850,len(audio)))
        a.vlines([times[g[len(g)//2]] for g in groups],[audio[g].min() for g in groups],
                 [audio[g].max() for g in groups],color=colors[i],lw=.45)
        a.set(ylabel=lab+'\nampl.',ylim=(-vmax,vmax))
        artist=b.pcolormesh(lo+t,f[mask]/1000,dbm,vmin=-90,vmax=-30,cmap='magma',shading='auto',
                            linewidth=.05,edgecolors='face',antialiased=False)
        b.set(ylabel='Freq. (kHz)',yticks=[0,2,4])
    cb=fig.colorbar(artist,ax=[axes[1],axes[3]],aspect=20,pad=.01,shrink=.88)
    cb.solids.set_rasterized(False);cb.set_label('STFT magnitude (dB re 1)',fontsize=7)
    tracks=['Reference activity','Adapted NSD','Reference words','Raw ASR','Separated ASR']
    for j,label in enumerate(tracks):
        for r in table[table.track.eq(label)].itertuples():
            a,b=max(lo,r.start),min(hi,r.end)
            if b>a:
                axes[-1].broken_barh([(a,b-a)],(j-.29,.58),facecolors=['#637674','#247889','#637674',colors[0],colors[1]][j],
                                      edgecolors='white',linewidth=.35)
            else:axes[-1].vlines(a,j-.3,j+.3,color=colors[-1],lw=.55)
    axes[-1].set(yticks=range(5),yticklabels=tracks,ylim=(4.6,-.6),xlabel='Recording time (s)')
    for ax in axes:
        ax.set_xlim(lo,hi)
        for b in [turn.start,turn.end]:
            if lo<=b<=hi:ax.axvline(b,color='#958275',lw=.75,ls='--')
    name='notsofar_separated_word_case_'+cohort.replace('/','_')
    cap=(f"First previously fully covered reference turn losing a word after new recognition, ordered by "
         f"recording and start time among retained matched target waveforms. {sid}, {device}, reference "
         f"{turn.speaker}, utterance {turn.utterance_id}. The raw microphone covered {turn.raw_correct} of "
         f"{turn.reference_tokens} reference tokens and the re-decoded beamformed stream covered {turn.enhanced_correct}. "
         "Dashed rules mark the reference interval. Equal waveform and spectrogram scales show the original levels. "
         "Timeline word intervals retain original timestamps and text in the accompanying CSV. This is a selected "
         "illustration of damage under the fixed speaker mapping.")
    save_figure(fig,name,cap,table)
    arrays=out/'case_arrays.npz'
    np.savez_compressed(arrays,waveforms=w,sample_rate=sr,start_sample=first,frequency_hz=f[mask],time_seconds=lo+t,stft_db=db)
    save(out/'case.json',dict(status='measured',figure=name,source_sha256=digest(parent),key=key,
        selection='First eligible damaged turn, sorted by recording, reference start and utterance ID.',
        utterance=turn.utterance_id,slot=stream['slot'],arrays_sha256=digest(arrays),
        table_sha256=digest(Path('results/tables')/(name+'.csv')),eligible_damage_turns=len(candidates)))


if __name__=='__main__':
    main()
