"""Measured channel response repeatability; no physical-angle or near-field claim."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];a=json.loads((R/'results/hardware_analysis.json').read_text());runs=json.loads((R/'results/hardware/runs.json').read_text());features=[];rows=[]
for run in runs:
 if len(run['devices'])!=1:continue
 d=run['devices'][0];x,sr=sf.read(run['raw']);det=next(q for q in a['matched'] if q['group']==run['group']);assert det['valid']
 for k,t in enumerate(det['observed_seconds']):
  yy=x[round(t*sr):round(t*sr)+3840]
  f,tt,z=stft(yy,fs=sr,nperseg=256,noverlap=128,axis=0,boundary=None)
  z=z[(f>=500)&(f<=5000)];cross=(z*np.conj(z[:,0:1,:])).mean(-1);den=(abs(z[:,0,:])**2).mean(-1)
  h=cross/(den[:,None]+np.max(den)*.001);h/=np.sqrt((abs(h)**2).mean())
  features.append(h.ravel());rows.append(dict(device=d,marker=k,time=t))
F=np.stack(features);F/=np.linalg.norm(F,axis=1,keepdims=True)
templates=np.stack([F[[j for j,q in enumerate(rows) if q['device']==d and q['marker']<2]].mean(0) for d in range(10)])
templates/=np.linalg.norm(templates,axis=1,keepdims=True)
for j,r in enumerate(rows):
 r['pred_device']=int(np.argmax(np.real(F[j]@templates.conj().T)));r['heldout_marker']=r['marker']>=2
similarity=np.real(templates@templates.conj().T)
result=dict(rows=rows,heldout_marker_accuracy=float(np.mean([q['pred_device']==q['device'] for q in rows if q['heldout_marker']])),template_similarity=similarity.tolist(),limitations=['Same probe code and same playback hardware across train/test markers; device coloration, code-estimation bias and room response are confounded with geometry.','Not held-out device, speaker, room or acoustic calibration session.','Cannot identify physical angles without USB-angle mapping.','Relative channel transfer estimate; not calibrated impulse response, DRR, direct-path steering or spherical-wave verification.'])
(R/'results/calibration_repeatability.json').write_text(json.dumps(result,indent=2))
fig,axs=plt.subplots(1,2,figsize=(10,4));theta=np.arange(10)*2*np.pi/10
axs[0].scatter(.3*np.cos(theta),.3*np.sin(theta));axs[0].scatter([0],[0],marker='s')
for d,t in enumerate(theta):axs[0].text(.33*np.cos(t),.33*np.sin(t),str(d),ha='center')
axs[0].set(xlim=(-.4,.4),ylim=(-.4,.4),xlabel='nominal x (m)',ylabel='nominal y (m)',title='User-confirmed floor marks; z unknown');axs[0].set_aspect('equal')
im=axs[1].imshow([q['channel_relative_db'] for q in a['calibration']],vmin=-30,vmax=0,aspect='auto');axs[1].set(xlabel='ALSA channel index',ylabel='USB index, NOT angle label',title='10 isolated recordings: measured relative RMS');fig.colorbar(im,ax=axs[1],label='dB');fig.tight_layout();fig.savefig(R/'plots/geometry_and_responses.png',dpi=160)
fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(similarity,vmin=-1,vmax=1,cmap='coolwarm');ax.set(xlabel='USB device index',ylabel='USB device index',title='Relative transfer cosine similarity; 2 markers/device');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(R/'plots/measured_response_similarity.png',dpi=160)
print('Held-out-marker USB classification',result['heldout_marker_accuracy'],'(device/code/geometry confounded)')
