"""Emit per-meeting compact FP32 native posterior, FP16 mean hidden and activity. No labels."""
from pathlib import Path
import json,sys,time,os
import numpy as np, soundfile as sf
from data.scenes import atomic
base=Path('v12')
def paths(job):
 if job=='css':
  root=Path('../../../practice/datasets/libri_css/exp/data-orig/for_release')
  return [(f'css{i:02}',next((root/['0L','OV20','OV40'][(i-1)%3]).glob(f'*session{i}*/record/raw_recording.wav'))) for i in range(1,10)]
 data=json.load(open(base/job/f'{job}.json'))
 return [(r['id'],Path(r['paths'][0])) for r in data]
def main(job):
 from inference.acoustic import Nemotron,compact,torch
 torch.set_num_threads(int(os.getenv('WORKERS',5)))
 dev=os.getenv('DEVICE','cpu')
 if dev=='cuda':
  assert torch.cuda.mem_get_info()[0]>6500*2**20
  torch.cuda.set_per_process_memory_fraction(.32)
 rows=[(f,k,base/'cache'/(f+'_ac.npz')) for f,k in paths(job) if not (base/'cache'/(f+'_ac.npz')).exists()]
 if not rows:return
 m=Nemotron('0.32',dev)
 t=time.monotonic()
 audio=[]
 for name,path,_ in rows:
  with sf.SoundFile(path) as f:
   assert f.samplerate==16000
   audio.append(np.concatenate([chunk[:,0].copy() for chunk in f.blocks(blocksize=32000,dtype='float32',always_2d=True)]))
 lengths=[(len(x)+3839)//3840 for x in audio]
 wave=np.stack([np.pad(x,(0,max(lengths)*3840-len(x))) for x in audio])
 del audio
 parts=[]
 for i,(_,d,dt) in enumerate(m.stream(wave),1):
  parts.append(compact(d))
  if i%50==0:print(job,i,max(lengths),round(dt,4),round(time.monotonic()-t,2),flush=True)
  for j,n in enumerate(lengths):
   if n==i:
    atomic(rows[j][-1],**{k:np.concatenate([z[k][j] for z in parts]) for k in parts[0]})
    print('done',rows[j][0],i,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main(sys.argv[1])
