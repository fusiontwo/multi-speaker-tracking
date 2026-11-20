"""Independent tone gate, measured bandlimited transfer estimates and conditional DOA."""
import itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal,fft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hardware_validation import R,dump,peak

def main():
    runs=json.loads((R/'results/hardware/runs.json').read_text());isol={r['devices'][0]:r for r in runs if r['label'].startswith('isolated')}
    summaries=[];details=[]
    for run in runs:
        good=[]
        for row in run['rows']:
            d=row['device'];base=isol[d]['rows'][d];relative=[10*np.log10((a['power']+1e-30)/(b['power']+1e-30)) for a,b in zip(row['tones'],base['tones'])]
            tone=all(t['snr_db']>10 for t in row['tones']) and min(relative)>-20
            if tone and row['requested']:good.append(d)
            details.append(dict(label=run['label'],device=d,requested=row['requested'],code=row['code_valid'],tone=bool(tone),tone_relative_db=relative,
                minimum_tone_snr=min(t['snr_db'] for t in row['tones'])))
        summaries.append(dict(label=run['label'],backend=run['backend'],requested=len(run['devices']),code_valid=sum(x['code_valid'] for x in run['rows']),
             tone_valid=len(good),code_devices=[x['device'] for x in run['rows'] if x['code_valid']],tone_devices=good,
             all_exit_zero=all(t['returncode']==0 for t in run['timings'])))
    dump(R/'results/hardware_summary.json',dict(summary=summaries,details=details,ten_gate=any(r['requested']==10 and r['code_valid']==10 and r['tone_valid']==10 for r in summaries)))
    pd.DataFrame(summaries).to_csv(R/'results/hardware_summary.csv',index=False)
    probes=np.load(R/'data/calibration/templates.npz')['probes'];raws=[sf.read(isol[d]['raw'],dtype='float32')[0] for d in range(10)]
    summed=np.sum(raws,axis=0);positive=[]
    for d in range(10):positive.append(dict(device=d,markers=[peak(summed,probes[d],t) for t in [2,5,8]]))
    dump(R/'results/detector_positive_control.json',dict(type='digital sum of isolated captures; NOT physical simultaneous playback',results=positive))
    pos=np.array(json.loads((R/'data/geometry.json').read_text())['microphone_positions_by_assumed_pcm_channel']);angles=np.arange(0,360,.5)
    unit=np.array([np.sin(np.deg2rad(angles)),np.cos(np.deg2rad(angles)),np.zeros(len(angles))]).T
    near=np.linalg.norm(.30*unit[:,None,:]-pos[None,:,:],axis=-1)/343
    far=-(unit@pos.T)/343
    pairs=list(itertools.combinations(range(16),2));irs=[];cal=[];spectra=[]
    for d in range(10):
        x=raws[d];markers=isol[d]['rows'][d]['markers'];p=probes[d];nfft=8192;pre=128
        estimates=[];windows=[]
        for marker in markers:
            # Fixed reference channel, signed correlation and fractional alignment.
            # The gate's absolute/max-channel peak is deliberately NOT an IR alignment reference.
            center=round(marker['time']*16000);lo=center-32
            cross=signal.correlate(x[lo:center+33+len(p),0],p,mode='valid',method='fft')
            k=int(np.argmax(cross));frac=0.
            if 0<k<len(cross)-1:
                den=cross[k-1]-2*cross[k]+cross[k+1]
                if abs(den)>1e-20:frac=float(.5*(cross[k-1]-cross[k+1])/den)
            a=lo+k-pre;y=x[a:a+nfft]
            phase=np.exp(2j*np.pi*fft.rfftfreq(nfft)*frac)
            y=fft.irfft(fft.rfft(y,axis=0)*phase[:,None],n=nfft,axis=0);windows.append(y)
            P=fft.rfft(p,n=nfft);Y=fft.rfft(y,n=nfft,axis=0);H=Y*P.conj()[:,None]/(abs(P[:,None])**2+1e-3*max(abs(P)**2))
            estimates.append(fft.irfft(H,n=nfft,axis=0)[:4096])
        h=np.mean(estimates[:2],axis=0);h[-512:]*=np.linspace(1,0,512)[:,None];irs.append(h.astype('float32'))
        pred=signal.fftconvolve(p[:,None],h,axes=0)[:len(windows[2])];truth=windows[2][:len(pred)]
        correlations=[float(np.corrcoef(pred[:,ch],truth[:,ch])[0,1]) for ch in range(16)]
        z=windows[1][pre:pre+len(p)];n=4096;F=fft.rfft(z,n=n,axis=0);freq=fft.rfftfreq(n,1/16000);band=(freq>=500)&(freq<=4000)
        scores_near=np.zeros(len(angles));scores_far=np.zeros(len(angles));pair_delays=[];coherences=[]
        for i,j in pairs:
            cross=F[:,i]*F[:,j].conj();cross=cross/(abs(cross)+1e-20)*band
            cc=fft.irfft(cross,n=n*16);axis=fft.fftfreq(n*16,d=1/(16000*16)) # not used for lag; explicit sample index below
            lag=np.arange(-160,161);gcc=cc[lag%(n*16)];delay=lag[np.argmax(gcc)]/(16000*16);pair_delays.append(delay)
            for delays,scores in [(near,scores_near),(far,scores_far)]:
                dt=(delays[:,i]-delays[:,j])*16000*16;scores+=np.interp(dt,lag,gcc)
            f,coh=signal.coherence(z[:,i],z[:,j],fs=16000,nperseg=512)
            coherences.append(float(np.mean(coh[(f>=500)&(f<=4000)])))
        f,ps=signal.welch(z,fs=16000,nperseg=512,axis=0)
        spectra.append(ps);rms=np.sqrt(np.mean(z*z,axis=0));cov=(z.T@z)/len(z)
        cal.append(dict(device=d,channel_rms=rms.tolist(),relative_db=(20*np.log10((rms+1e-20)/rms.max())).tolist(),
            gcc_pairs=pairs,gcc_delays_s=pair_delays,coherence_mean=float(np.mean(coherences)),covariance=cov.tolist(),
            near_doa_deg=float(angles[scores_near.argmax()]),far_doa_deg=float(angles[scores_far.argmax()]),
            near_srp_peak=float(scores_near.max()),far_srp_peak=float(scores_far.max()),
            transfer_holdout_channel_correlation=correlations,mean_holdout_correlation=float(np.mean(correlations)),
            absolute_doa_error_deg=None,physical_angle=None))
    np.savez(R/'data/measured_transfer.npz',impulse_responses=np.stack(irs),sample_rate=16000,arbitrary_common_delay_samples=128,
        frequency_hz=f,power_spectra=np.stack(spectra))
    dump(R/'results/array_calibration.json',dict(calibration=cal,
        method='ridge FFT deconvolution using first two isolated probes; third probe holdout; 256ms bandlimited source-to-array response',
        limitations=['The PCM-to-MIC correspondence is still an assumption.','DOA uses nominal geometry and z=0; no independently measured USB-angle labels.',
                    'Transfer estimates include speaker, room and electronics; unknown absolute propagation removed by alignment.',
                    'Bandlimited short probe does not establish full-band RIR or long reverberation decay.','Holdout uses same random probe repeated; not a new speech-source validation.']))
    fig,ax=plt.subplots(figsize=(10,4));labels=[s['label'] for s in summaries];xx=np.arange(len(labels))
    ax.plot(xx,[s['requested'] for s in summaries],'k--',label='requested');ax.plot(xx,[s['code_valid'] for s in summaries],'o',label='code + timing');ax.plot(xx,[s['tone_valid'] for s in summaries],'x',label='independent tones')
    ax.set_xticks(xx,labels,rotation=75);ax.set_ylabel('Acoustically detected devices');ax.legend();fig.tight_layout();fig.savefig(R/'plots/playback_validation.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));im=ax.imshow([c['relative_db'] for c in cal],aspect='auto');fig.colorbar(im,ax=ax,label='dB relative to loudest channel');ax.set(xlabel='PCM channel, 0 based',ylabel='USB path index',title='Isolated measured channel responses');fig.tight_layout();fig.savefig(R/'plots/channel_responses.png',dpi=160);plt.close(fig)
    print('SUMMARY',[(s['label'],s['code_valid'],s['tone_valid']) for s in summaries],flush=True)
    print('DOA_CONDITIONAL',[(c['device'],c['near_doa_deg'],c['far_doa_deg'],c['mean_holdout_correlation']) for c in cal],flush=True)

if __name__=='__main__':main()
