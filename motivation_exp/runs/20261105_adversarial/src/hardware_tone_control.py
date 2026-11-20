"""Independent frequency-coded validation; no mixer/output volume changes."""
import json,time,concurrent.futures,threading,subprocess
import numpy as np
import soundfile as sf
from scipy import signal
from hardware_gate import discover,hw,RUN
from motivation.common import dump
sinks=discover();freqs=[613,887,1153,1447,1741,2089,2441,2833,3259,3761];folder=RUN/'results/hardware/tones';folder.mkdir(exist_ok=True)
for d,f in enumerate(freqs):
 x=np.zeros(6*48000);t=np.arange(19200)/48000
 for sec in [2,4]:
  for k,ff in enumerate([f,f+71]):
   a=int((sec+k*.4)*48000);x[a:a+len(t)]=.04*np.sin(2*np.pi*ff*t)*signal.windows.tukey(len(t),.15)
 sf.write(folder/f'd{d}.wav',np.column_stack([x,x]),48000,subtype='PCM_16')
runs=[]
for gi,ds in enumerate([[d] for d in range(10)]+[list(range(10)),list(range(10))]):
 pool=concurrent.futures.ThreadPoolExecutor(len(ds));jobs=[];anchor=[];barrier=threading.Barrier(len(ds))
 def play(d):
  barrier.wait();t=time.perf_counter();r=subprocess.run(['aplay','-D',f'hw:{sinks[d]["properties"]["alsa.card"]},0',str(folder/f'd{d}.wav')],capture_output=True,text=True,timeout=10)
  return dict(device=d,start=t-anchor[0],returncode=r.returncode,stderr=r.stderr)
 def begin():
  anchor.append(time.perf_counter());jobs.extend(pool.submit(play,d) for d in ds)
 try:raw=hw.record(f'tone_control_{gi}',8,begin);tm=[j.result() for j in jobs]
 finally:pool.shutdown()
 runs.append(dict(devices=ds,raw=str(raw),timings=tm));dump(RUN/'results/hardware_tone_runs.json',runs);print('TONE',gi,ds,flush=True)
