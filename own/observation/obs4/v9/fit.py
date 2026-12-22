"""Training and validation only. Frozen speaker assignment, out-of-fold treatment labels."""
import torch,time,json,sys
from torch.nn import functional as nnf
from v9.model import *
from v9.cache import rows,pack,RAW
from training.features import match,annotation
def record(job,r):
 name=r['id']
 with np.load(base/'cache'/f'{job}_{name}.npz') as z:d={k:z[k].astype('f') for k in z.files}
 y=annotation(r)[0];start=r.get('start',0)//160 if job in ('crop','grow') else 0
 y=y[start:start+len(d['p'])*24]
 return d,y
def attach(d,y,fold):
 n=len(d['p']);valid=np.arange(n*24)<len(y)
 yy=match(y,d['p'].reshape(-1,8)[:len(y)]>=.5)[0]
 return dict(**d,y=np.pad(yy,((0,len(valid)-len(y)),(0,0))).reshape(n,24,8),valid=valid.reshape(n,24),fold=np.full(n,fold))
def dataset(split,extended):
 data=[]
 for i in range(32 if split=='train' else 8):
  with np.load(base/'cache'/f'syn_{split}_{i:04}.npz') as z,np.load(RAW/f'audio_{split}_{i:04}.npz') as a:
   v={k:z[k].astype('f') for k in z.files}
   for j,y in enumerate(a['y']):
    sl=slice(j*24,j*24+24)
    data.append(attach({k:t[sl] for k,t in v.items()},y,(i+j)%2))
 real=[]
 for job in ([split,'grow'] if split=='train' and extended=='grow' else [split]):
  for i,r in enumerate(rows(job)):
   if split=='train' and job==split and i>=8 and extended!='train':break
   d,y=record(job,r)
   real.append(attach(d,y,i%2))
 return pack(data),pack(real)
def subset(d,ix):
 return {k:v[ix] for k,v in d.items()}
def outcomes(d,h):
 p,y,v=d['p'],d['y'],d['valid'];b=p>=.5
 add=h&~b
 rec=(add&y).any(-1);fp=(add&~y).any(-1)
 exact=(b==y).all(-1)
 extra=add.any(-1)&(b.sum(-1)>=y.sum(-1))
 return (np.stack([rec,fp&exact,fp,extra],-1)*v[:,:,None]).astype('f').mean(1)
def value(r):
 return r[...,0]-.25*r[...,1]-.12*r[...,2]-r[...,3]
def grid(d,score):
 # Use the real dev set to choose the operating point. Require a positive
 # gain in each validation domain when feasible.
 y=d['y'];p=d['p'];b=p>=.5
 q=np.where(b,-1,score);best=q.argmax(-1)
 ok=np.take_along_axis(y,best[...,None],axis=2)[...,0]
 eligible=(b.sum(-1)==1)&d['valid']
 exact=(y==b).all(-1)
 payoff=ok.astype('f')-(y.sum(-1)<=1)-.25*exact-.12*(~ok)
 binidx=np.minimum(100,(q.max(-1)[eligible]*100).astype(int))
 def sums(v):return np.bincount(binidx,weights=v[eligible],minlength=101)[::-1].cumsum()[::-1]/d['valid'].sum()
 return np.stack([sums(payoff),sums(exact),sums(ok),sums(~ok)],-1)
def choose(m,dev):
 stats=[]
 for d in dev:
  per=[grid(d,predict(m,d['common'],d['space'][:,j],d['p'])) for j in [0,1]]
  stats.append(np.mean(per,0))
 g=np.stack(stats,1)
 obj=.75*g[:,1,0]+.25*g[:,0,0]
 obj[(g[:,:,1].max(1)>.005)|(np.arange(101)<20)]=-1
 k=obj.argmax()
 return dict(score=float(obj[k]),threshold=float(k/100),dev=g[k].tolist())
def fit(train,dev,tag,seed,variant='all',epochs=10):
 torch.manual_seed(seed)
 m=Head(variant);opt=torch.optim.AdamW(m.parameters(),lr=.003)
 p=train['p'];b=p>=.5
 valid=(~b)&(b.sum(2,keepdims=True)==1)&train['valid'][:,:,None]
 mask=patches(valid);sel=mask.any(3)
 c=train['common'][sel]
 space=np.stack([train['space'][:,j][sel] for j in [0,1]],1)
 # Keep low-posterior negatives for calibration and training of first appearances.
 x=torch.tensor(np.concatenate([np.repeat(c[:,None],2,1),space],2))
 t=torch.tensor(patches(train['y'])[sel],dtype=torch.float32)
 w=torch.tensor(mask[sel],dtype=torch.float32)
 logit=prior(p)[sel]
 m.mu.copy_(x.mean((0,1)));m.sd.copy_(x.std((0,1)).clamp(min=.004))
 best=-np.inf;history=[];start=time.time()
 for epoch in range(epochs):
  m.train();losses=[]
  for idx in torch.randperm(len(x)).split(4096):
   z=m(x[idx],logit[idx,None])
   loss=(nnf.binary_cross_entropy_with_logits(z,t[idx,None].expand_as(z),reduction='none')*w[idx,None]).mean()
   opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),3,error_if_nonfinite=True);opt.step();losses.append(loss.item())
  m.eval()
  seldev=choose(m,dev)
  r=dict(epoch=epoch,loss=float(np.mean(losses)),grad=float(gn),seconds=time.time()-start,**seldev)
  history.append(r)
  if seldev['score']>best:
   best=seldev['score']
   torch.save(dict(state=m.state_dict(),selection=r,seed=seed,variant=variant),base/'ckpt'/f'{tag}.pt')
  torch.save(dict(state=m.state_dict(),optimizer=opt.state_dict(),epoch=epoch,random=torch.get_rng_state(),history=history),base/'ckpt'/f'last_{tag}.pt')
 (base/'logs'/f'{tag}.json').write_text(json.dumps(history,indent=2))
 print(tag,len(x),max(history,key=lambda r:r['score']),time.time()-start,flush=True)
 return load(tag)
def actions(d,m,t):
 return np.stack([outcomes(d,emit(d['p'],predict(m,d['common'],d['space'][:,j],d['p']),t)) for j in [0,1]],1)
def route(train,dev,seed):
 labels=np.zeros((len(train['p']),2,4),'f')
 for j in [0,1]:
  ix=train['fold']==j
  model,sel=load(f'fold{j}')
  labels[ix]=actions(subset(train,ix),model,sel['threshold'])
 m,sel=load('all13')
 outcomes_dev=[actions(d,m,sel['threshold']) for d in dev]
 torch.manual_seed(seed);model=Router()
 x=torch.tensor(train['scout']);y=torch.tensor(labels)
 model.mu.copy_(x.mean((0,1)));model.sd.copy_(x.std((0,1)).clamp(min=.005))
 opt=torch.optim.AdamW(model.parameters(),lr=.002)
 history=[];best=-np.inf
 target=value(y);delta=target-target.mean(1,keepdims=True)
 start=time.time()
 for epoch in range(24):
  for idx in torch.randperm(len(x)).split(512):
   rates,diff=model(x[idx]);u=delta[idx]
   loss=nnf.binary_cross_entropy(rates,y[idx])+5*((diff-u).square()*(1+12*u.abs())).mean()
   opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),3,error_if_nonfinite=True);opt.step()
  scores=[]
  for d,actual in zip(dev,outcomes_dev):
   a=model.choose(d['scout'])[0]
   scores.append(float(value(actual)[np.arange(len(a)),a].mean()))
  score=.75*scores[1]+.25*scores[0]
  r=dict(epoch=epoch,loss=loss.item(),grad=float(gn),score=score,dev=scores,seconds=time.time()-start)
  history.append(r)
  if score>best:
   best=score;torch.save(dict(state=model.state_dict(),selection=r,seed=seed),base/'ckpt'/f'route{seed}.pt')
 (base/'logs'/f'route{seed}.json').write_text(json.dumps(history,indent=2))
 print('route',seed,max(history,key=lambda v:v['score']),flush=True)
if __name__=='__main__':
 torch.set_num_threads(2)
 tr=pack(dataset('train',sys.argv[1]));dev=dataset('dev',None)
 print('blocks',len(tr['p']),[len(d['p']) for d in dev],flush=True)
 for arg in sys.argv[2:]:
  if arg.startswith('fold'):
   j=int(arg[-1]);fit(subset(tr,tr['fold']!=j),dev,arg,13)
  elif arg=='route':
   for seed in (13,42,73):route(tr,dev,seed)
  else:
   seed=int(arg[-2:]);fit(tr,dev,arg,seed,arg[:-2])
