"""Only film-free, label-free frozen backbone extraction. One independent cache per meeting."""
import json,time,sys,torch
from data.scenes import RAW,np,sf,atomic
from inference.acoustic import compact,Nemotron
from v9.freeze import base
def run(mode,device):
 torch.set_num_threads(4 if device=='cpu' else 2)
 if device=='cuda':
  free,total=torch.cuda.mem_get_info()
  assert free>6500*2**20
  torch.cuda.set_per_process_memory_fraction(.36)
 model=Nemotron('0.32',device)
 for job in mode:
  cohort='test' if job in ('test','crop') else job
  rows=json.load(open(base/'configs'/f'{cohort}.json'))
  def path(r):return base/'cache'/f"{job}_{r['id']}_ac.npz"
  rows=[r for r in rows if not path(r).exists() and not (RAW/f"ac_{r['id']}.npz").exists()]
  n=5 if device=='cpu' else 16
  for i in range(0,len(rows),n):
   chunk=rows[i:i+n]
   data=[sf.read(r['paths'][0],start=r.get('start',0) if job in ('crop','grow') else 0,frames=r['blocks']*3840+1440 if job in ('crop','grow') else -1,dtype='float32')[0] for r in chunk]
   sizes=[chunk[0]['blocks'] if job in ('crop','grow') else (len(x)+3839)//3840 for x in data]
   samples=max(sizes)*3840+(1440 if job in ('crop','grow') else 0)
   audio=np.stack([np.pad(x,(0,samples-len(x))) for x in data])
   begin=time.time();parts=[]
   for step,(_,d,_) in enumerate(model.stream(audio),1):
    parts.append(compact(d))
    if step%50==0:print(job,i,len(chunk),step,max(sizes),round(time.time()-begin,1),flush=True)
    for j,sz in enumerate(sizes):
     if step==sz:atomic(path(chunk[j]),**{k:np.concatenate([v[k][j] for v in parts]) for k in parts[0]})
    if step==max(sizes):break
   print(job,i+len(chunk),'finished',time.time()-begin,flush=True)
if __name__=='__main__':run(sys.argv[2:],sys.argv[1])
