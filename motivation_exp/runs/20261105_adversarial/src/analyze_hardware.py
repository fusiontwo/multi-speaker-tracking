"""Matched-code gate and channel responses. No geometric identity is inferred."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];FS=16000

def ncc(x,p):
    if x.ndim==1:x=x[:,None]
    if p.ndim==1:p=np.repeat(p[:,None],x.shape[1],axis=1)
    c=signal.fftconvolve(x,p[::-1],mode='valid',axes=0)
    e=signal.fftconvolve(x*x,np.ones((len(p),1)),mode='valid',axes=0)
    return abs(c)/np.sqrt(np.maximum(e,1e-18)*np.maximum((p*p).sum(0),1e-18))

def peak(x,p,t,span=.8):
    lo=max(0,int((t-.15)*FS));hi=min(len(x),int((t+span)*FS)+len(p))
    c=ncc(x[lo:hi],p);idx,ch=np.unravel_index(np.argmax(c),c.shape)
    return float(c[idx,ch]),(lo+idx)/FS,int(ch)

def main():
 runs=json.loads((R/'results/hardware/runs.json').read_text());probes=np.load(R/'results/hardware/stimuli/templates_16k.npz')['probes']
 rows=[];captured={};cal=[];templates={};features=[]
 for run in runs:
    x,fs=sf.read(run['raw']);assert fs==FS and x.shape[1]==16
    captured[run['group']]=x
    for tm in run['timings']:
        d=tm['device'];markers=[]
        for tt in [1+d*.3,6,8.5,11,13.5]:
            v,t,ch=peak(x,probes[d],tm['host_start_relative']+tt)
            markers.append(dict(correlation=v,observed_seconds=t,channel=ch))
        rows.append(dict(group=run['group'],concurrent=len(run['devices']),device=d,returncode=tm['returncode'],markers=markers,raw_code_present=sum(m['correlation']>.15 for m in markers[1:])>=3))
        if len(run['devices'])==1:
            t=markers[1]['observed_seconds'];a=max(0,int(t*FS)-160);templates[d]=x[a:a+len(probes[d])+960].copy()
            yy=x[int(markers[1]['observed_seconds']*FS):int(markers[1]['observed_seconds']*FS)+len(probes[d])]
            rms=np.sqrt(np.mean(yy**2,axis=0));noise=np.sqrt(np.mean(x[:8000]**2,axis=0))
            delays=[]
            for ch in range(16):
                cc=signal.correlate(yy[:,ch],yy[:,0],method='fft');center=len(yy)-1;v=cc[center-16:center+17];delays.append((np.argmax(abs(v))-16)/FS*1000)
            cal.append(dict(device=d,code_correlation=markers[0]['correlation'],channel_rms=rms.tolist(),channel_relative_db=(20*np.log10((rms+1e-12)/(rms.max()+1e-12))).tolist(),probe_to_background_db=(20*np.log10((rms+1e-12)/(noise+1e-12))).tolist(),relative_delay_ms=delays,valid_complete=tm['returncode']==0 and min(m['correlation'] for m in markers[1:])>.15))
 # Absent device controls in isolated recordings, calibration only. Threshold fixed before concurrency scoring.
 null=[]
 for d,p in templates.items():
    for run in runs:
        if len(run['devices'])==1 and run['devices'][0]!=d:
            v,_,_=peak(captured[run['group']],p,6)
            null.append(dict(template_device=d,active_device=run['devices'][0],max_ncc=v))
 response_threshold=max(.12,max(z['max_ncc'] for z in null)+.02)
 # Primary detector is the prespecified independently generated source code, not a noisy response template.
 threshold=.15
 matched=[]
 for run in runs:
    x=captured[run['group']]
    for tm in run['timings']:
        d=tm['device'];obs=[];scores=[]
        for tt in [6,8.5,11,13.5]:
            v,t,ch=peak(x,probes[d],tm['host_start_relative']+tt);obs.append(t);scores.append(v)
        slope,intercept=np.polyfit([6,8.5,11],obs[:3],1);res=np.array(obs)-(slope*np.array([6,8.5,11,13.5])+intercept)
        # Drift is not accepted unless every marker is present and independent fourth residual passes.
        present=min(scores)>threshold
        valid=present and tm['returncode']==0 and max(abs(res))<.004
        matched.append(dict(group=run['group'],concurrent=len(run['devices']),device=d,returncode=tm['returncode'],scores=scores,observed_seconds=obs,code_present=present,valid=bool(valid),offset_seconds=float(intercept) if present else None,relative_drift_ppm=float((slope-1)*1e6) if valid else None,heldout_residual_ms=float(res[-1]*1000) if present else None))
 summary=[]
 for run in runs:
    rr=[r for r in matched if r['group']==run['group']]
    summary.append(dict(group=run['group'],concurrent=len(run['devices']),present=sum(r['code_present'] for r in rr),valid=sum(r['valid'] for r in rr),devices=run['devices'],valid_devices=[r['device'] for r in rr if r['valid']]))
 result=dict(primary_detector='original bandlimited random probe NCC, prespecified 0.15 threshold; all four steady markers required',response_template_threshold_diagnostic=response_threshold,threshold=threshold,null_control_count=len(null),matched=matched,summary=summary,raw_codes=rows,calibration=cal,null_controls=null,ten_source_gate_pass=all(r['valid']==10 for r in summary if r['concurrent']==10) and any(r['concurrent']==10 for r in summary),limitations=['Probe windows only; no long-duration drift/dropout guarantee.','Matched acoustic codes establish presence, not one-to-one physical cabinet routing.','USB index is not physical Speaker angle.','No measured DOA, DRR or calibrated impulse response; channel correlations include speaker and room effects.'])
 (R/'results/hardware_analysis.json').write_text(json.dumps(result,indent=2))
 pd.DataFrame(summary).to_csv(R/'results/h00_summary.csv',index=False)
 fig,ax=plt.subplots(figsize=(8,4));a=[s for s in summary if s['concurrent']>1];ax.plot([s['concurrent'] for s in a],[s['valid'] for s in a],'o-',label='Verified codes');ax.plot([1,10],[1,10],'k--',label='All active');ax.set(xlabel='Open playback devices',ylabel='Verified acoustic codes',title='EXP-H00: direct ALSA, four overlap markers / device');ax.legend();fig.text(.02,.01,'UMA16v2, 16 kHz capture / 48 kHz playback; short-run validation, not speech recovery',fontsize=8);fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(R/'plots/h00_concurrency.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4));im=ax.imshow([c['channel_relative_db'] for c in cal],aspect='auto',vmin=-30,vmax=0);ax.set(xlabel='Capture channel (0-based; geometry unverified)',ylabel='USB path index',title='EXP-01 partial: measured probe RMS relative to loudest channel');fig.colorbar(im,ax=ax,label='dB relative');fig.text(.02,.01,'10 isolated device recordings; RMS at second marker; uncalibrated SPL',fontsize=8);fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(R/'plots/measured_channel_response.png',dpi=180);plt.close(fig)
 print(json.dumps({'threshold':threshold,'summary':summary},indent=2))
if __name__=='__main__':main()
