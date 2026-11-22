"""Show actual waveforms, spectra and time evidence for label-certain word changes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import stft
from evaluation.io import digest,read_jsonl
from experiments.figures import plt,save
from experiments.replay_phase_calibration import audio,assets,ROOT

BASE=Path('results/metrics/replay_matched_actions/first32')


def main():
    true=read_jsonl(BASE/'bounds/utterance_bounds.jsonl');gold=read_jsonl(BASE/'instances.jsonl')
    source=read_jsonl('results/metrics/patse_original_asr/clean_sources.jsonl');index=assets()
    fig,axes=plt.subplots(3,2,figsize=(7.45,4.05),sharex='col',layout='constrained',gridspec_kw={'height_ratios':[.75,1.25,1.]})
    values=[];meta=[]
    for j,(event,title) in enumerate([('guaranteed_gain','Recovered words'),('guaranteed_damage','Lost words')]):
        selected=[x for x in true if x['clock_s']==.03 and x[event]]
        if len(selected)!=1:raise ValueError('Expected the unique certain event in this registered subset')
        key=selected[0]
        row=next(r for r in gold if all(r[k]==key[k] for k in ['recording','uid','session','slot','clock_s']))
        predfile=ROOT/'recordings'/(Path(key['recording']).stem+'.json')
        pred=json.loads(predfile.read_text())
        if index[key['recording']]!=pred['input_sha256']:raise ValueError('Changed original waveform')
        y=audio(key['recording'],index)
        if y.ndim!=2 or y.shape[1]!=4:raise ValueError('Expected native four-channel replay')
        rate=16000;start=row['start_s'];end=row['end_s']
        a=max(0,round((start-.40)*rate));b=min(len(y),round((end+.40)*rate))
        x=y[a:b,0];t=np.arange(a,b)/rate-start
        def add(kind,**kwargs):values.append(dict(case=title,uid=row['uid'],measure=kind,**kwargs))
        ax=axes[0,j];ax.set_title(title+' · '+row['uid'],fontsize=8.8)
        for ix in range(0,len(x),64):
            block=x[ix:ix+64]
            add('waveform_envelope',t_s=t[ix],low=block.min(),high=block.max())
        env=pd.DataFrame([r for r in values if r['case']==title and r['measure']=='waveform_envelope'])
        ax.fill_between(env.t_s,env.low,env.high,color='#334f63',linewidth=.3)
        limit=max(abs(x).max()*1.05,1e-4);ax.set_ylim(-limit,limit)
        if j==0:ax.set_ylabel('Mic 1\namplitude')
        f,ts,z=stft(x,fs=rate,nperseg=256,noverlap=128,boundary=None,padded=False)
        spectrum=np.maximum(20*np.log10(np.maximum(abs(z),1e-8)),-85)
        ts=ts+a/rate-start
        bx=axes[1,j];mesh=bx.pcolormesh(ts,f/1000,spectrum,shading='auto',cmap='magma',vmin=-85,vmax=-25,rasterized=False)
        for i,tm in enumerate(ts):
            for k,hz in enumerate(f):add('spectrum_dBFS',t_s=tm,frequency_Hz=hz,value=spectrum[k,i])
        if j==0:bx.set_ylabel('Frequency (kHz)')
        cx=axes[2,j];slot=key['slot'];activity={r['speaker']:r['reference_activity'] for r in source if r['session']==key['session']}
        others=[iv for k,v in activity.items() if k!=slot for iv in v]
        lanes=[('Target GT',[(a+.03,b+.03) for a,b in activity[slot]],'#2b786f'),
               ('Other GT',[(a+.03,b+.03) for a,b in others],'#8a9d65'),
               ('Raw VAD',[(s['start'],s['end']) for s in pred['asr']['raw']['segments']],'#718aa3'),
               ('Target VAD',[(s['start'],s['end']) for s in pred['asr'][slot]['segments']],'#a15c56')]
        for k,(name,seq,color) in enumerate(lanes):
            for lo,hi in seq:
                lo=max(lo-start,t[0]);hi=min(hi-start,t[-1])
                if hi<=lo:continue
                cx.broken_barh([(lo,hi-lo)],(3-k-.27,.54),facecolor=color)
                add('activity',series=name,t_s=lo,end_s=hi)
        cx.set_yticks(range(4),[z[0] if j==0 else '' for z in lanes[::-1]],fontsize=7)
        cx.set_ylim(-.5,3.5);cx.set_xlim(t[0],t[-1]);cx.set_xlabel('Time from utterance onset (s)')
        for c in axes[:,j]:
            for edge in (0,end-start):c.axvline(edge,color='#5e93a2',linestyle='--',lw=.65)
        meta.append(dict(event=event,recording=key['recording'],recording_sha256=pred['input_sha256'],asr_sha256=digest(predfile),
            uid=key['uid'],start_s=start,end_s=end,reference=row['reference'],raw=row['raw_hypothesis'],extracted=row['empirical_hypothesis']))
    cb=fig.colorbar(mesh,ax=axes[1,:].tolist(),fraction=.026,pad=.01);cb.solids.set_rasterized(False);cb.set_label('dBFS',fontsize=7);cb.ax.tick_params(labelsize=6)
    (BASE/'qualitative_cases.json').write_text(json.dumps(dict(cases=meta,estimator=digest('evaluation/segment_word_bounds.py'),
        source_bounds=digest(BASE/'bounds/summary.json'),figure_code=digest(__file__)),indent=2)+'\n')
    save(fig,'replay_verified_word_cases','The only timing-certain lexical recovery and damage in this 32-dialogue cohort. The left target regains “how brown”. The right target loses “cried the professor”. Top rows show min/max PCM amplitude and the STFT magnitude of the same real reference microphone. The timeline compares released target/other-speaker activity with Silero segmentation of the raw and extracted audio. Dashed lines mark the acoustically registered original utterance. Word-level times are unavailable. Time zero is local to each panel.',pd.DataFrame(values))
    print([(m['event'],m['uid']) for m in meta])


if __name__=='__main__':main()
