"""Fixed V9 algorithms on all available training-meeting blocks. No test data reads."""
from pathlib import Path
import torch,time,sys
import v9.model as m, v9.fit as f
def main():
 torch.set_num_threads(3)
 t=time.time()
 tr=f.pack(f.dataset('train','train'));dev=f.dataset('dev',None)
 f.base=m.base=Path('v10')
 print('blocks',len(tr['p']),'seconds',tr['valid'].sum()*.01,'dev',[len(d['p']) for d in dev],flush=True)
 for tag in (sys.argv[1:] or ['all13','fold0','fold1','route13','acoustic13','raw13','no_phase13','no_hidden13','no_memory13','all42','route42','all73','route73']):
  if (f.base/'logs'/f'{tag}.json').is_file() and (f.base/'ckpt'/f'{tag}.pt').is_file():continue
  if tag.startswith('fold'):f.fit(f.subset(tr,tr['fold']!=int(tag[-1])),dev,tag,13)
  elif tag.startswith('route'):f.route(tr,dev,int(tag[-2:]))
  else:f.fit(tr,dev,tag,int(tag[-2:]),tag[:-2])
 print('done',time.time()-t)
if __name__=='__main__':main()
