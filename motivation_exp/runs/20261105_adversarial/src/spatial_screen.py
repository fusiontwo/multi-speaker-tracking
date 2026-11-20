"""Level A only: exact spherical propagation at nominal 30cm. Not measured steering."""
import sys,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];B=R.parents[1];sys.path.insert(0,str(B/'src'))
from motivation.metrics import sisdr
SR=16000;C=343.;rng=np.random.default_rng(20261105)
mic=np.array([[a*.042-.063,b*.042-.063,0.] for a in range(4) for b in range(4)])
sources=json.loads((B/'data/sources/manifest.json').read_text());rows=[];cache={}
for pair in range(5):
 dry=[]
 for s in sources[2*pair:2*pair+2]:
  x,fs=sf.read(s['path']);assert fs==SR;x=x/(np.sqrt(np.mean(x*x))+1e-12)*.03;dry.append(x)
 n=max(map(len,dry))+2048;nf=2**int(np.ceil(np.log2(n)));f=np.fft.rfftfreq(nf,1/SR)
 for angle in [36,72,108,144,180]:
  pos=np.array([[.3,0,0],[.3*np.cos(np.deg2rad(angle)),.3*np.sin(np.deg2rad(angle)),0]])
  d=np.linalg.norm(pos[:,None]-mic[None],axis=2);H=.3/d[:,:,None]*np.exp(-2j*np.pi*f[None,None,:]*d[:,:,None]/C)
  imgs=np.array([np.fft.irfft(np.fft.rfft(x,nf)[None]*h,nf,axis=1)[:,:n] for x,h in zip(dry,H)])
  mix=imgs.sum(0)+rng.normal(0,.0001,(16,n));X=np.fft.rfft(mix,nf,axis=1)
  dsfar=-mic[:,0]/C;dsnear=(d[0]-d[0,0])/C;ref=imgs[0,0]
  methods={'single_ch0':mix[0]}
  for name,chs,tau,amp in [('far_DAS_16',np.arange(16),dsfar-dsfar[0],np.ones(16)),('near_DAS_16',np.arange(16),dsnear,d[0]/d[0,0]),('near_DAS_4',np.array([0,3,12,15]),dsnear,d[0]/d[0,0])]:
   t=time.perf_counter();Y=(X[chs]*np.exp(2j*np.pi*f[None]*tau[chs,None])*amp[chs,None]).mean(0);methods[name]=np.fft.irfft(Y,nf)[:n]
  # Known target AND interferer steering: upper-bound LCMV, not deployable MVDR.
  t=time.perf_counter();a=H[0]/H[0,0];b=H[1]/H[1,0];a=a.T;b=b.T
  aa=(a.conj()*a).sum(1).real;bb=(b.conj()*b).sum(1).real;ab=(a.conj()*b).sum(1)
  den=aa*bb-abs(ab)**2+1e-3
  w=(bb[:,None]*a-ab.conj()[:,None]*b)/den[:,None]
  methods['oracle_LCMV_16']=np.fft.irfft((w.conj()*X.T).sum(1),nf)[:n]
  for name,y in methods.items():
   rows.append(dict(level='A',pair=pair,angle_deg=angle,method=name,si_sdr=sisdr(ref,y),si_sdri=sisdr(ref,y)-sisdr(ref,mix[0]),reference='target microphone-0 image',geometry='nominal 4x4 42mm, radius 0.30m, z=0',reverberation='none',overlap='both start together; actual duration varies',source_count=2,known_source_locations=True))
   cache[f'{pair}_{angle}_{name}']=y.astype(np.float32)
# Analytic mismatch from exact simulated transfer, no physical calibration claim.
p=np.array([.30,0,0]);d=np.linalg.norm(mic-p,axis=1);plane=.30-mic[:,0];err=(d-plane)/C;err-=err.mean()
summary=dict(geometry_status='manufacturer_nominal_microphone_grid; source positions assumed; not measured',radius_m=.30,spacing_m=.042,max_centered_plane_delay_error_us=float(max(abs(err))*1e6),max_phase_error_4khz_deg=float(max(abs(err))*4000*360),spherical_channel_amplitude_range_db=float(20*np.log10(max(d)/min(d))),measured_array_doa_error=None,measured_drr=None)
(R/'results/nominal_nearfield.json').write_text(json.dumps(summary,indent=2));pd.DataFrame(rows).to_csv(R/'results/nominal_angular_screen.csv',index=False)
np.savez_compressed(R/'data/nominal_angular_audio.npz',**cache)
df=pd.DataFrame(rows);fig,ax=plt.subplots(figsize=(7,4))
for method,g in df.groupby('method'):ax.plot(g.groupby('angle_deg').si_sdri.mean(),marker='o',label=method)
ax.set(xlabel='Source angular separation (degrees)',ylabel='Mean SI-SDR improvement (dB)',title='Level A: ideal 30 cm direct-path simulation');ax.legend(fontsize=8);fig.text(.02,.01,'5 fixed source pairs × 5 angles; target mic-0 reference; known geometry; no measured room or ASR',fontsize=8);fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(R/'plots/nominal_angular_separation.png',dpi=180)
print(summary)
