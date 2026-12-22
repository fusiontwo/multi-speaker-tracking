import time,os,queue,threading,json,sys
import soundfile as sf,torch,numpy as np
from models.nemo import Nemotron
from models.phase import PhaseCoder
from inference.stream import Streaming
from inference.arrays import records,UMA
from data.scenes import RAW,atomic
clock=time.perf_counter
def paced(engine,steps=100,label=None):
 engine.reset()
 q=queue.Queue(maxsize=512)
 failures=[]
 files=[sf.SoundFile(f) for f in records('n01')[0]['paths']]
 for f in files:f.seek(16000*60)
 def source():
  for i in range(9+steps*24):
   due=start+.01*(i+1)
   time.sleep(max(0,due-clock()))
   x=np.stack([f.read(160,dtype='float32') for f in files],1)
   try:q.put_nowait((x,due,clock()))
   except queue.Full:
    failures.append(i);break
  q.put(None)
 resident=lambda: int(open("/proc/self/statm").read().split()[1])*os.sysconf("SC_PAGE_SIZE")
 beg=resident()
 start=clock()
 thread=threading.Thread(target=source);thread.start()
 rows=[];lat=[];depth=[];rss=[];comp=[];wait=[];copy=[]
 while True:
  d=q.get()
  if d is None:break
  x,due,arr=d
  t=clock();res=engine.push(x);end=clock()
  comp.append(end-t)
  if res is not None:
   rows.append(res);lat.append(end-due);wait.append(t-arr);copy.append(arr-due)
   depth.append(q.qsize());rss.append(resident())
 thread.join()
 for f in files:f.close()
 elapsed=clock()-start
 raw={k:np.stack([v[k] for v in rows]) for k in rows[0]}
 atomic(RAW/('paced_'+(label or engine.mode)+'.npz'),**raw,completion=lat,backlog=depth,rss=rss,compute=comp,queue_delay=wait,arrival=copy)
 quant=lambda x:np.percentile(np.array(x)*1e3,[50,95,99]).tolist()
 # per-frame age measured from frame start. First frame in a chunk waits 330 ms, last 100 ms.
 age=np.array(lat)[:,None]+.33-np.arange(24)*.01
 return dict(cpu_threads=torch.get_num_threads(),steps=steps,mode=engine.mode,complete=len(rows),audio_s=steps*.24,output_s=len(rows)*.24,elapsed_s=elapsed,compute_rtf=sum(comp)/(.24*len(rows)),wall_rtf=elapsed/(.24*steps),queue_ms=quant(wait),ingress_ms=quant(copy),compute_ms=quant(np.array(comp)[32::24]),e2e_ms=quant(age),first_ms=quant(age[:,0]),stages_p50_ms=np.median(raw['stages_ms'],axis=0).tolist(),deadline=.24,late=int((np.array(lat)>.24).sum()),maxqueued=max(depth),dropped_10ms=len(failures),maxrss=max(rss),rss_growth=max(rss)-beg,spkcache=int(raw['cache'].max()),fifo=int(raw['fifo'].max()),invoked=int((raw['action']>=0).sum()))
if __name__=='__main__':
 assert not torch.cuda.is_available()
 torch.set_num_threads(2)
 n=Nemotron();p=PhaseCoder()
 for mode in sys.argv[1:]:
  e=Streaming(n,p,UMA,mode)
  for _ in range(33):e.push(np.zeros((160,16),'f'))
  report=paced(e)
  print(report,flush=True)
  (RAW/('paced_'+mode+'.json')).write_text(json.dumps(report,indent=2))
