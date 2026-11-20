"""Independent tone diagnostic. Thresholds are diagnostic, not tuned labels."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
runs=json.loads((R/'results/hardware_tone_runs.json').read_text())
freqs=[613,887,1153,1447,1741,2089,2441,2833,3259,3761]
rows=[]
for i,r in enumerate(runs):
 x,sr=sf.read(r['raw'],always_2d=True)
 f,t,z=stft(x,fs=sr,nperseg=4096,noverlap=3072,axis=0)
 p=(abs(z)**2).mean(axis=1)
 for d,base in enumerate(freqs):
  keys=[]
  for ff in [base,base+71]:
   sig=p[abs(f-ff)<8].sum(axis=0)
   noise=p[(abs(f-ff)>20)&(abs(f-ff)<45)].mean(axis=0)*sum(abs(f-ff)<8)
   for lo,hi in [(1.8,3.5),(3.8,5.5)]:
    mask=(t>lo)&(t<hi);j=np.where(mask)[0][np.argmax(sig[mask])]
    keys.append(dict(power=float(sig[j]),snr_db=float(10*np.log10((sig[j]+1e-20)/(noise[j]+1e-20))),time=float(t[j])))
  rows.append(dict(run=i,device=d,requested=d in r['devices'],keys=keys))
for r in rows:
 ref=next(q for q in rows if q['run']==r['device'] and q['device']==r['device'])
 r['relative_db']=[float(10*np.log10((q['power']+1e-20)/(a['power']+1e-20))) for q,a in zip(r['keys'],ref['keys'])]
 r['detected']=all(q['snr_db']>10 and db>-20 for q,db in zip(r['keys'],r['relative_db']))
out=dict(protocol='All four tone bursts: local spectral SNR >10 dB AND power relative to isolated device >-20 dB; diagnostic threshold, not calibration-trained.',rows=rows)
(R/'results/hardware_tone_analysis.json').write_text(json.dumps(out,indent=2))
for i,r in enumerate(runs):
 print(i,r['devices'],'detected',[q['device'] for q in rows if q['run']==i and q['requested'] and q['detected']])
fig,ax=plt.subplots(figsize=(10,4))
for i in [10,11]:
 vals=[min(q['relative_db']) for q in rows if q['run']==i]
 ax.plot(range(10),vals,'o-',label=f'All 10, repetition {i-9}')
ax.axhline(-20,color='gray',ls='--');ax.set(xlabel='USB device index (not angle)',ylabel='Weakest of 4 tone bursts, dB vs isolated',title='Level B H00: 10 isolated + 2 simultaneous recordings; 16-channel mean power')
ax.legend();fig.tight_layout();fig.savefig(R/'plots/h00_tone_control.png',dpi=160)
