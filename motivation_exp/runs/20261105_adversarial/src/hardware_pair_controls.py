import json,time,concurrent.futures
from pathlib import Path
import numpy as np
import soundfile as sf
from hardware_gate import discover,hw,RUN,BASE
from analyze_hardware import peak
from motivation.common import dump
sinks=discover();groups=[[0,1],[0,4],[0,7],[4,7],[0,4,7],[0,4,7],[0,4,7]]
# Same digital source probes; enough silence for device wake-up.
probes=np.load(RUN/'results/hardware/stimuli/templates_16k.npz')['probes'];out=[]
import subprocess
for g,devices in enumerate(groups):
 jobs=[];anchor=[];pool=concurrent.futures.ThreadPoolExecutor(len(devices))
 def play(d,k):
  time.sleep(k*.25) # deliberately stagger ALSA stream opening; stored offset, never assumed simultaneous start
  t=time.perf_counter();p=subprocess.run(['aplay','-D',f'hw:{sinks[d]["properties"]["alsa.card"]},0','--disable-resample',str(RUN/f'results/hardware/stimuli/device_{d:02}.wav')],capture_output=True,text=True,timeout=24)
  return dict(device=d,start=t-anchor[0],returncode=p.returncode,stderr=p.stderr)
 def begin():
  anchor.append(time.perf_counter());jobs.extend(pool.submit(play,d,k) for k,d in enumerate(devices))
 try:raw=hw.record(f'pair_control_{g}',19,begin);tm=[j.result() for j in jobs]
 finally:pool.shutdown()
 x,sr=sf.read(raw);rows=[]
 for t in tm:
  vv=[peak(x,probes[t['device']],a+t['start']) for a in [6,8.5,11,13.5]]
  rows.append(dict(**t,peaks=vv,present=min(v[0] for v in vv)>.15))
 out.append(dict(group=g,devices=devices,raw=str(raw),rows=rows));dump(RUN/'results/hardware_pair_controls.json',out)
 print('PAIR',devices,[r['device'] for r in rows if r['present']],flush=True)
