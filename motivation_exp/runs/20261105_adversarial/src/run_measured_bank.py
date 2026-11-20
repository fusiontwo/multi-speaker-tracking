"""Static measured-response filter bank. All ten locations scanned, active IDs hidden."""
import sys,json,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parents[1]/'src'))
from motivation.models import Models
from run_baselines import score
FS=16000;N=512;HOP=128
cal=json.loads((R/'results/hardware_analysis.json').read_text());runs=json.loads((R/'results/hardware/runs.json').read_text());vectors=[];start=time.perf_counter()
for d in range(10):
 run=next(q for q in runs if q['devices']==[d]);x,sr=sf.read(run['raw']);det=next(q for q in cal['matched'] if q['group']==run['group']);obs=[]
 for t in det['observed_seconds'][:2]:
  y=x[round(t*FS):round(t*FS)+3840];f,_,z=stft(y,fs=FS,nperseg=N,noverlap=N-HOP,axis=0,boundary=None);obs.append(z)
 z=np.concatenate(obs,axis=-1);cov=np.einsum('fct,fdt->fcd',z,z.conj())/z.shape[-1];val,vec=np.linalg.eigh(cov);a=vec[:,:,-1];a*=np.exp(-1j*np.angle(a[:,0:1]));vectors.append(a)
A=np.stack(vectors,axis=-1);G=np.einsum('fck,fcl->fkl',A.conj(),A);lam=.01*np.trace(G,axis1=1,axis2=2).real/10
W=A@np.linalg.inv(G+lam[:,None,None]*np.eye(10)[None]);W[(f<500)|(f>5800)]=0
np.savez_compressed(R/'results/measured_filter_bank.npz',A=A,W=W,frequency=f)
(R/'experiments/measured_bank_protocol.json').write_text(json.dumps(dict(calibration='First two steady markers per isolated USB device; dominant spatial covariance eigenvector',filter='10-output regularized LCMV-like inverse, lambda=.01 mean Gram diagonal; 500-5800 Hz only',active_ids_provided=False,angles_provided=False,measured_position_templates=True,source_speaker_mapping_provided=False,limitations='Device spectral response and room are included; static calibration-dependent bank, not direct-path steering or novel algorithm',calibration_compute_seconds=time.perf_counter()-start),indent=2))
model=Models(diarize=False);out=R/'results/measured_bank_normalized';out.mkdir(exist_ok=True)
for s in json.loads((R/'data/replay_three_v2_scenes.json').read_text()):
 p=out/f'{s["id"]}.json'
 if p.exists():continue
 x,sr=sf.read(s['audio'],dtype='float32',always_2d=True);normalization_gain=float(.2/(np.max(abs(x))+1e-12));x=x*normalization_gain;t=time.perf_counter();f,tt,z=stft(x,fs=sr,nperseg=N,noverlap=N-HOP,axis=0);Y=np.einsum('fck,fct->fkt',W.conj(),z);waves=[]
 for d in range(10):_,y=istft(Y[:,d,:],fs=sr,nperseg=N,noverlap=N-HOP);waves.append(y[:len(x)].astype('float32'))
 spatialsec=time.perf_counter()-t;words=[];diar=[];streams=[]
 for d,y in enumerate(waves):
  activity,vsec=model.vad(y)
  for q in activity:diar.append(dict(**q,speaker=f'location_{d}'))
  if activity:rec=model.transcribe(y,vad=True)
  else:rec=dict(text='',words=[],seconds=0,avg_logprob=-10.,no_speech_prob=1.)
  for w in rec['words']:w['speaker']=f'location_{d}'
  words+=rec['words'];streams.append(dict(location=d,vad=activity,vad_seconds=vsec,asr=rec))
 result=dict(scene=s['id'],concurrent=s['concurrent'],rotation=s['rotation'],streams=streams,spatial_seconds=spatialsec,normalization_gain=normalization_gain,normalization='One common scene gain to raw 16-channel peak .2; no new acoustic information',seconds=spatialsec+sum(q['vad_seconds']+q['asr']['seconds'] for q in streams),words=words,diar=diar,**score(s,diar,words))
 p.write_text(json.dumps(result,indent=2));print('BANK',s['id'],result['cpwer']['cpwer'],len({w['speaker'] for w in words}),flush=True)
