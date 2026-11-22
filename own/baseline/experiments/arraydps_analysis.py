"""Analysis of the corrected, completed ArrayDPS pilot; no full-model recovery claims."""
from pathlib import Path
import json,dataclasses
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import stft
from evaluation.io import read_jsonl,load_audio,write_jsonl
from evaluation.metrics import word_errors
from experiments.figures import save,plt
from meeteval.wer.wer.orc import orc_word_error_rate
ROOT=Path('results/metrics/arraydps_overlap_v2')
def main():
 cases=json.loads(Path('configs/arraydps_overlap_candidates.json').read_text());rows=[];utterances=[];paired=[]
 for i,c in enumerate(cases):
  folder=ROOT/f'case_{i:02d}';run=json.loads((folder/'run.json').read_text());asr=json.loads((folder/'asr.json').read_text())
  if run.get('adapter_version')!=2:raise ValueError('Do not analyze superseded adapter outputs')
  m=run['measurements'][0];scores={}
  for action,out in asr['outputs'].items():
   ordered=[asr['references'][u['speaker']] for u in sorted(c['utterances'],key=lambda u:u['start'])]
   orc=dataclasses.asdict(orc_word_error_rate(ordered,out['hypotheses']))
   sep_seconds=run['preprocessing_seconds']+m['sampling_and_postfilter_seconds'] if action=='arraydps_3ch' else 0.
   row=dict(case=i,action=action,dataset='libricss',session=c['session'],leakage_group='libricss:session0',duration=c['duration'],
    cpWER=out['cpwer']['error_rate'],cp_errors=out['cpwer']['errors'],reference_words=out['cpwer']['length'],orcWER=orc['error_rate'],orc_errors=orc['errors'],
    insertions=out['cpwer']['insertions'],deletions=out['cpwer']['deletions'],substitutions=out['cpwer']['substitutions'],
    separator_seconds=sep_seconds,asr_seconds=out['asr_seconds'],measured_processing_seconds=sep_seconds+out['asr_seconds'],
    measured_processing_RTF=(sep_seconds+out['asr_seconds'])/c['duration'],separator_load_seconds=run['model_load_seconds'] if sep_seconds else 0.,asr_load_seconds=asr['model_load_seconds'],
    peak_separator_gpu_bytes=m['peak_gpu_memory_bytes'] if sep_seconds else None,mixture_reconstruction_snr_db=m['mixture_reconstruction_snr_db'] if sep_seconds else None,
    oracle_source_count=True,oracle_segmentation=True,candidate_detection_seconds=None,flops=None,
    costs_note='Warm processing includes separation/preprocessing/ASR; excludes oracle candidate construction, scoring and disk write. Cold loads separate. NOT full scheduler end-to-end RTF.')
   rows.append(row);scores[action]=row
   # cpWER assignment is local to this two-utterance segment, not a session ID tracker.
   assignment=dict(out['cpwer']['assignment'])
   for u in c['utterances']:
    h=assignment.get(u['speaker']);hyp=out['hypotheses'].get(h,'');err=word_errors(asr['references'][u['speaker']],hyp)
    utterances.append(dict(case=i,dataset='libricss',session=c['session'],recording='array',utterance_id=u['utterance_id'],ground_truth_speaker=u['speaker'],start=u['start'],end=u['end'],duration=u['end']-u['start'],action=action,channel_subset=[0] if action=='raw_channel_0' else [0,1,2],reference=asr['references'][u['speaker']],hypothesis=hyp,**err,exact_transcript=err['errors']==0,segment_cp_assignment=h,
     speaker_level_miss=None,utterance_level_miss=None,artifact=None,hallucinated_acoustics=None,session_tracking_evaluated=False))
  b=scores['raw_channel_0'];s=scores['arraydps_3ch'];paired.append(dict(case=i,duration=c['duration'],raw_cpWER=b['cpWER'],arraydps_cpWER=s['cpWER'],delta_cpWER=s['cpWER']-b['cpWER'],raw_orcWER=b['orcWER'],arraydps_orcWER=s['orcWER'],delta_orcWER=s['orcWER']-b['orcWER'],mixture_reconstruction_snr_db=s['mixture_reconstruction_snr_db'],additional_measured_seconds=s['measured_processing_seconds']-b['measured_processing_seconds']))
 df=pd.DataFrame(rows);pair=pd.DataFrame(paired);ut=pd.DataFrame(utterances)
 Path('results/recovery_oracle').mkdir(exist_ok=True);write_jsonl('results/failure_analysis/arraydps_transcript_records.jsonl',utterances)
 df.to_csv('results/tables/arraydps_pilot_metrics.csv',index=False);pair.to_csv('results/tables/arraydps_paired.csv',index=False)
 aggregate=[]
 for action,g in df.groupby('action'):
  aggregate.append(dict(action=action,cases=len(g),reference_words=int(g.reference_words.sum()),cpWER=g.cp_errors.sum()/g.reference_words.sum(),orcWER=g.orc_errors.sum()/g.reference_words.sum(),measured_processing_RTF=g.measured_processing_seconds.sum()/g.duration.sum(),median_processing_seconds=g.measured_processing_seconds.median(),peak_separator_gpu_GiB=None if action=='raw_channel_0' else g.peak_separator_gpu_bytes.max()/2**30,independent_clusters=1,ci_low=None,ci_high=None))
 summary=dict(status='cross_dataset_oracle_segment_pilot_only',cases=len(cases),utterances=len(ut)//2,audio_seconds=pair.duration.sum(),aggregate=aggregate,
  cp_improved_cases=int((pair.delta_cpWER<0).sum()),cp_worsened_cases=int((pair.delta_cpWER>0).sum()),cp_tied_cases=int((pair.delta_cpWER==0).sum()),
  orc_improved_cases=int((pair.delta_orcWER<0).sum()),orc_worsened_cases=int((pair.delta_orcWER>0).sum()),
  zero_oracle_cp_gain=bool((pair.delta_cpWER>=0).all()),source_count='oracle2',boundaries='oracle',FLOPs=None,damage_hallucination_labels='not annotated',
  caution='No trained diarizer; cpWER penalizes merging reference speakers into one raw ASR stream. ORC-WER separately measures lexical transcription without forcing one stream per reference speaker. Neither gives session speaker misses.')
 Path('results/metrics/arraydps_pilot_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
 fig,axes=plt.subplots(1,2,figsize=(7.05,2.7))
 for ax,metric in zip(axes,['cpWER','orcWER']):
  x=100*pair['raw_'+metric];y=100*pair['arraydps_'+metric];limit=max(x.max(),y.max())*1.08
  ax.plot([0,limit],[0,limit],color='#999999',ls='--',lw=1,label='Equal error');ax.scatter(x,y,color='#0072B2',s=28,edgecolors='white',linewidths=.5,label='Measured segment')
  for i,xx,yy in zip(pair.case,x,y):ax.annotate(str(i),(xx,yy),xytext=(-10,-9) if i==3 else (3,3),textcoords='offset points',fontsize=6)
  ax.set(xlabel=f'Raw channel 0 {metric} (%)',ylabel=f'ArrayDPS {metric} (%)',xlim=(-limit*.02,limit),ylim=(0,limit),title=f'{metric} · lower is better');ax.grid(alpha=.17)
 axes[0].legend(frameon=False,fontsize=7);fig.tight_layout()
 save(fig,'arraydps_asr_paired','Paired ASR errors on ten prespecified two-utterance LibriCSS development segments. The official trained ArrayDPS prior runs 400 steps with effective released-code settings, oracle source count two and oracle segment boundaries. Both conditions use the same Whisper-large-v3-turbo CPU-int8 decoder. cpWER enforces speaker-stream consistency; supplemental ORC-WER permits reference utterance combination. Values above 100% are possible through insertions and are not clipped. Points above the diagonal indicate harm. All segments come from parent session0, so no independent-session confidence interval is available.',pair)
 fig,axes=plt.subplots(1,2,figsize=(7.05,2.65));g=df[df.action=='arraydps_3ch']
 axes[0].bar(g.case,g.separator_seconds,color='#0072B2',label='Preprocess + separator');axes[0].bar(g.case,g.asr_seconds,bottom=g.separator_seconds,color='#E69F00',label='Two-output ASR');axes[0].set(xlabel='Segment ID',ylabel='Measured processing time (s)',xticks=g.case);axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False,fontsize=6.5,columnspacing=.8,handlelength=1.)
 axes[1].plot(g.case,g.peak_separator_gpu_bytes/2**30,'s-',color='#009E73',label='Separator peak');axes[1].set(xlabel='Segment ID',ylabel='Peak CUDA allocation (GiB)',xticks=g.case);axes[1].legend(frameon=False,fontsize=7)
 for ax in axes:ax.grid(axis='y',alpha=.17)
 fig.tight_layout();save(fig,'arraydps_compute_pilot','Measured warm processing cost and CUDA allocation for the same ten ArrayDPS pilot segments on one RTX5080. ASR runs on CPU with four threads. CUDA timing is synchronized and peak allocation reset per trial. Cold model loads, GT-based candidate selection, scoring and disk writes are not included; this figure must not be labeled an end-to-end recovery-scheduler benchmark. FLOPs are unmeasured.',g)
 # ASR exact transcript matrix, not missed-speaker recovery.
 pivot=ut.pivot(index=['case','utterance_id'],columns='action',values='exact_transcript').astype(int)
 from matplotlib.colors import ListedColormap,BoundaryNorm
 cmap=ListedColormap(['#ECEFF1','#0072B2']);norm=BoundaryNorm([-.5,.5,1.5],cmap.N)
 fig,ax=plt.subplots(figsize=(7.05,1.65));mesh=ax.pcolormesh(np.arange(len(pivot)+1),np.arange(3),pivot[['raw_channel_0','arraydps_3ch']].T,cmap=cmap,norm=norm,rasterized=False);ax.invert_yaxis();ax.set(yticks=[.5,1.5],yticklabels=['Raw channel 0','ArrayDPS 3 ch'],xticks=np.arange(len(pivot))+.5,xticklabels=[f'{i}.{j%2}' for j,(i,_) in enumerate(pivot.index)],xlabel='Segment.reference utterance (local cpWER assignment)');cb=fig.colorbar(mesh,ax=ax,ticks=[0,1],fraction=.025);cb.solids.set_rasterized(False);cb.ax.set_yticklabels(['Error','Exact']);fig.tight_layout()
 save(fig,'arraydps_exact_transcript_heatmap','Exact normalized transcript matches after segment-local cpWER assignment. Blue means zero word edit errors; white means one or more errors or an unassigned reference. This is not session speaker tracking, a diarization miss matrix, or a seven-model recovery matrix. Empty raw assignments can result from its single-stream output even when the words are present. Reference IDs, texts and hypotheses are retained in the per-utterance records.',ut)
 # Qualitative case selection is transparent and unfavorable cases are retained.
 chosen=int(pair.loc[pair.delta_orcWER.idxmax(),'case']);c=cases[chosen];folder=ROOT/f'case_{chosen:02d}';a=json.loads((folder/'asr.json').read_text())
 sessions=read_jsonl('results/manifests/sessions.jsonl');s=next(s for s in sessions if s['dataset']=='libricss' and s['session']==c['session']);raw,sr=load_audio(s['recordings'][0],c['start'],c['end'],[0]);x=raw[:,0]
 fig,axes=plt.subplots(4,1,figsize=(7.05,4.7),sharex=True,gridspec_kw={'height_ratios':[1,1.3,.8,.8]})
 t=np.arange(len(x))/sr;axes[0].plot(t,x,color='#444444',lw=.5,label='Original ch. 0');axes[0].set_ylabel('Amplitude');axes[0].legend(frameon=False,fontsize=7,loc='upper right')
 f,tt,z=stft(x,sr,nperseg=512,noverlap=384,boundary=None);db=20*np.log10(np.maximum(abs(z),1e-8));levels=np.arange(-70,1,5)
 # Filled contours are vector polygons in exported PDF/SVG.
 contour=axes[1].contourf(tt,f/1000,np.clip(db-db.max(),-70,0),levels=levels,cmap='magma');axes[1].set(ylabel='Frequency (kHz)',ylim=(0,8));cax=axes[1].inset_axes([1.015,0,.015,1]);fig.colorbar(contour,cax=cax,ticks=[-60,-30,0],label='dB rel. peak')
 for j,u in enumerate(c['utterances']):axes[2].broken_barh([(u['start']-c['start'],u['end']-u['start'])],(j-.3,.6),facecolors=['#0072B2','#D55E00'][j])
 axes[2].set(yticks=[0,1],yticklabels=[u['speaker'] for u in c['utterances']],ylabel='GT speaker')
 for j,segs in enumerate(a['outputs']['arraydps_3ch']['segments'].values()):
  for segment in segs:axes[3].broken_barh([(segment['start'],segment['end']-segment['start'])],(j-.3,.6),facecolors=['#0072B2','#D55E00'][j],alpha=.75)
 axes[3].set(yticks=[0,1],yticklabels=['Output 0','Output 1'],ylabel='ASR interval',xlabel='Time from oracle segment start (s)',xlim=(0,c['duration']))
 axes[0].set_title(f'Case {chosen}: largest measured ORC-WER degradation');fig.tight_layout()
 save(fig,'arraydps_qualitative_case','A measured unfavorable case, selected by largest ORC-WER increase among the fixed ten-case cohort. Panels show raw waveform, raw STFT magnitude (dB relative to the segment peak), GT utterance intervals and actual ArrayDPS-output ASR intervals. Output stream numbers are not inferred session speaker IDs, and ASR intervals are not diarization predictions. Text and word confidence remain in asr.json. This panel alone does not establish an acoustic hallucination.',ut[ut.case==chosen])
 np.savez_compressed('results/tables/arraydps_qualitative_signal.npz',waveform=x,sample_rate=sr,spectrogram_db=db,frequency_hz=f,frame_seconds=tt,case=chosen)
if __name__=='__main__':main()
