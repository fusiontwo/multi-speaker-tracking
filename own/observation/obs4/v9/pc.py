"""Read channel PCM in blocks and persist only the required frozen spatial tensors."""
from inference.arrays import array,groups
from models.phase import PhaseCoder
from data.scenes import sf,np,atomic,RAW
from v9.freeze import base
import sys,time,json,torch
def wave(r,job):
 crop=job in ('crop','grow')
 n=r['blocks']*3840 if crop else -1
 x=np.stack([sf.read(path,start=r['start'] if crop else 0,frames=n,dtype='float32')[0] for path in r['paths']],1)
 return np.pad(x,((0,-len(x)%3840),(0,0))).reshape(-1,3840,x.shape[1])
def rows(job):
 return json.load(open(base/'configs'/(('test' if job=='crop' else job)+'.json')))
def main():
 device=sys.argv[1]
 torch.set_num_threads(2)
 model=PhaseCoder().to(device)
 start=time.time()
 for job in sys.argv[2:]:
  for r in rows(job):
   f=base/'cache'/f"{job}_{r['id']}_pc.npz"
   if f.exists() or (RAW/f"array_{r['id']}.npz").exists(): continue
   x=wave(r,job);m=x.shape[-1];ids=groups(m,4)[0]
   w=np.pad(x.reshape(-1,m)[:,ids],((160,0),(0,0)))
   windows=np.lib.stride_tricks.sliding_window_view(w,4000,axis=0)[::3840].swapaxes(1,2)
   out=[]
   for j in range(0,len(x),32):
    pc=model(windows[j:j+32].copy(),array(m)[ids])
    out.append((pc['mean'][:,3].cpu().numpy(),pc['az'].cpu().numpy()))
   atomic(f,mid=np.concatenate([v[0] for v in out]).astype('f2'),az=np.concatenate([v[1] for v in out]).astype('f2'))
   print(job,r['id'],len(x),round(time.time()-start,2),flush=True)
if __name__=='__main__':main()
