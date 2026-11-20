"""Level B exploratory 1/2/3-source pilot, verified USB branches only."""
import json,time,threading,concurrent.futures,subprocess
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from hardware_gate import discover,hw,RUN,BASE
from analyze_hardware import peak
sinks=discover();old=json.loads((RUN/'results/audit/devices.json').read_text());assert [d['properties']['device.bus_path'] for d in sinks]==[d['properties']['device.bus_path'] for d in old]
sources=json.loads((BASE/'data/sources/manifest.json').read_text())[:3];devices=[0,4,7];probes=np.load(RUN/'results/hardware/stimuli/templates_16k.npz')['probes'];folder=RUN/'data/replay_three_v2';folder.mkdir(exist_ok=True);runs=[];scenes=[]
(RUN/'experiments/replay_three_v2_protocol.json').write_text(json.dumps(dict(level='B',source_ids=[s['id'] for s in sources],devices=devices,concurrent=[1,2,3],rotations=3,speech_rms=.03,seed=20261105,warmup_marker=1,calibration_markers=[2,2.5],heldout_markers=[12,13],revision='First 1s burst absent on all devices in v1; explicitly warm up and rerun, exclude v1. Threshold unchanged.',selection='first three existing isolated-headset snippets, before replay ASR; source identities reused from older exploratory corpus',claim='pilot only, not held-out speech identities; known USB angles unavailable'),indent=2))
for n in [1,2,3]:
 for rotation in range(3):
  ident=f'replayv2_n{n}_r{rotation}';active=[devices[(k+rotation)%3] for k in range(n)];files=[]
  for k,d in enumerate(active):
   x=np.zeros(15*48000);p=resample_poly(probes[d],3,1)
   for a in [1,2,2.5,12,13]:aa=round(a*48000);x[aa:aa+len(p)]=p
   speech,sr=sf.read(sources[k]['path']);speech=speech/(np.sqrt(np.mean(speech**2))+1e-12)*.03;speech=resample_poly(speech,3,1);assert max(abs(speech))<.9;aa=round(3.5*48000);x[aa:aa+len(speech)]=speech
   path=folder/f'{ident}_d{d}.wav';sf.write(path,np.column_stack([x,x]),48000,subtype='PCM_16');files.append(path)
  pool=concurrent.futures.ThreadPoolExecutor(n);barrier=threading.Barrier(n);anchor=[];jobs=[]
  def play(k,d):
   barrier.wait();t=time.perf_counter();p=subprocess.run(['aplay','-D',f'hw:{sinks[d]["properties"]["alsa.card"]},0',str(files[k])],capture_output=True,text=True,timeout=18);return dict(device=d,start=t-anchor[0],returncode=p.returncode,stderr=p.stderr)
  def begin():anchor.append(time.perf_counter());jobs.extend(pool.submit(play,k,d) for k,d in enumerate(active))
  try:raw=hw.record(ident,17,begin);timings=[j.result() for j in jobs]
  finally:pool.shutdown()
  x,sr=sf.read(raw,always_2d=True);checks=[];refs=[]
  for k,tm in enumerate(timings):
   d=tm['device'];marks=[peak(x,probes[d],tm['start']+a,span=.4) for a in [2,2.5,12,13]];ts=np.array([m[1] for m in marks]);slope,inter=np.polyfit([2,2.5],ts[:2],1);res=ts-(slope*np.array([2,2.5,12,13])+inter);ok=min(m[0] for m in marks)>.15 and max(abs(res[2:]))<.004 and tm['returncode']==0
   checks.append(dict(device=d,markers=marks,heldout_residual_ms=(res[2:]*1000).tolist(),valid=bool(ok)))
   # Speech snippet has 100 ms padding at either end from original extraction.
   a=float(inter+slope*3.5+.1-3.4);z=float(inter+slope*(3.5+sources[k]['duration']-.1)-3.4)
   refs.append(dict(id=f'{ident}_{sources[k]["speaker"]}',speaker=sources[k]['speaker'],start=a,end=z,text=sources[k]['text'],overlap_fraction=None,source_id=sources[k]['id'],device=d))
  valid=all(q['valid'] for q in checks);runs.append(dict(id=ident,raw=str(raw),devices=active,checks=checks,timings=timings,valid=valid))
  if valid:
   crop=folder/f'{ident}_16ch.wav';sf.write(crop,x[round(3.4*sr):round(8*sr)],sr,subtype='PCM_32');scenes.append(dict(id=ident,meeting=ident,audio=str(crop),duration=4.6,channels=16,segments=refs,diar_reference=refs,boundary_segments=[],level='B',concurrent=n,rotation=rotation,known_angles=False))
  (RUN/'results/replay_three_v2_runs.json').write_text(json.dumps(runs,indent=2));(RUN/'data/replay_three_v2_scenes.json').write_text(json.dumps(scenes,indent=2));print(ident,'VALID',valid,flush=True)
