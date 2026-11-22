"""A reproducibly selected real SC miss, with actual before/after timelines."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import stft
from evaluation.io import read_jsonl,load_audio
from experiments.figures import plt,save


def main():
    rows=read_jsonl('results/failure_analysis/estimated_spatial_recovery.jsonl')
    # Selection uses the initial miss only, not favorable refinement outcomes.
    chosen=min((r for r in rows if r['initial_miss']),key=lambda r:(r['session'],r['start'],r['utterance_id']))
    session=next(s for s in read_jsonl('results/manifests/sessions.jsonl') if s['session']==chosen['session'])
    before=next(p for p in read_jsonl('results/metrics/espnet_libricss_sc_dev/predictions.jsonl') if p['session']==session['session'])
    after=next(p for p in read_jsonl('results/metrics/mca_estimated_spatial_dev/predictions.jsonl') if p['session']==session['session'])
    mapping=next(p for p in read_jsonl('results/metrics/espnet_libricss_sc_dev/evaluation/metrics.jsonl') if p['session']==session['session'])['mapping']
    start=max(0,chosen['start']-1);end=min(session['recordings'][0]['duration'],chosen['end']+1)
    wave,sr=load_audio(session['recordings'][0],start,end);wave=wave[:,0]
    f,t,z=stft(wave,fs=sr,window='hann',nperseg=512,noverlap=256,boundary=None,padded=False)
    db=20*np.log10(np.maximum(abs(z),1e-8));mask=f<=4000
    fig,axes=plt.subplots(5,1,figsize=(7.05,5.8),sharex=True,
        gridspec_kw={'height_ratios':[.65,1.2,1,1,1],'hspace':.13})
    axes[0].plot(start+np.arange(len(wave))/sr,wave,color='#42566A',lw=.3)
    axes[0].set_ylabel('Amplitude',fontsize=7)
    artist=axes[1].pcolormesh(start+t,f[mask]/1000,db[mask],cmap='magma',vmin=-90,vmax=-25,
                            shading='auto',rasterized=False,edgecolors='face',linewidth=.08,antialiased=False)
    axes[1].set_ylabel('Frequency\n(kHz)',fontsize=7)
    speakers=sorted({r['speaker'] for r in session['utterances'] if r['start']<end and r['end']>start})
    speakers+=sorted(set(mapping.values())-set(speakers))
    palette=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#666666','#882255']
    records=[]
    for ax,label,turns,is_ref in zip(axes[2:],['Reference','Initial SC','SC + spatial'],
                                    [session['utterances'],before['segments'],after['segments']],[True,False,False]):
        visible=set()
        for turn in turns:
            a=max(start,turn['start']);b=min(end,turn['end'])
            if b<=a:continue
            speaker=turn['speaker'] if is_ref else mapping.get(turn['speaker'],'unmapped')
            if speaker not in speakers:speakers.append(speaker)
            index=speakers.index(speaker);visible.add(index)
            ax.broken_barh([(a,b-a)],(index-.36,.72),facecolors=palette[index%len(palette)])
            records.append(dict(stage=label,speaker=speaker,start=a,end=b,utterance_id=chosen['utterance_id']))
        ax.set_ylabel(label,fontsize=7)
        ax.set(yticks=range(len(speakers)),yticklabels=speakers)
        ax.tick_params(axis='y',labelsize=6,pad=1);ax.invert_yaxis()
        ax.axvspan(chosen['start'],chosen['end'],facecolor='#E69F00',alpha=.07,zorder=-1)
    for ax in axes:
        ax.set_xlim(start,end);ax.axvline(chosen['start'],color='#777777',ls=':',lw=.6);ax.axvline(chosen['end'],color='#777777',ls=':',lw=.6)
    axes[-1].set_xlabel('Recording time (s)')
    fig.subplots_adjust(left=.11,right=.90,top=.98,bottom=.075)
    box=axes[1].get_position()
    cax=fig.add_axes([.925,box.y0,.015,box.height])
    bar=fig.colorbar(artist,cax=cax)
    bar.solids.set_rasterized(False)
    bar.set_label('STFT magnitude (dB re 1)',fontsize=6,labelpad=2)
    bar.ax.tick_params(labelsize=6,pad=1)
    save(fig,'sc_qualitative_failure','The chronologically first initial SC miss in the predeclared OV40 development recording; selection does not depend on refinement success. Raw channel-0 waveform, its unnormalized STFT, reference speaker activity, initial estimated SC activity, and estimated-prior spatial refinement use the same absolute recording time. Dotted lines delimit the selected reference utterance. All predicted IDs use the initial session-global evaluation mapping, frozen for both stages. Full-file inference received no reference activity; reference annotation is used only for this retrospective visualization. This single case illustrates an activity error, not ASR correctness or acoustic hallucination. Source segment and complete numerical arrays are saved.',pd.DataFrame(records))
    np.savez_compressed('results/failure_analysis/sc_qualitative_failure_arrays.npz',waveform=wave,sample_rate=sr,
                        start_seconds=start,frequency_hz=f,stft_time_seconds=start+t,stft_complex=z)
    Path('results/failure_analysis/sc_qualitative_failure_selection.json').write_text(json.dumps(dict(
        selection='chronologically first initial SC miss in predeclared dev cohort, before considering refinement outcome',
        chosen=chosen,audio_path=session['recordings'][0]['audio_paths'][0],channel=0,start=start,end=end),indent=2))


if __name__=='__main__':main()
