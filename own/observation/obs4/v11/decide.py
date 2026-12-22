"""A GT-free single-action selector and diagnostic replay of alternative actions."""
from v11.train import Choice,root
from v9.model import emit,predict
from v9.features import History,block
from v9.live import rounded
from v9.prepare import cohort,name
from v9.attention import Attention,select
from data.scenes import atomic
import v9.model as model
import torch,numpy as np,json,sys
def policy(seed):
 m=Choice()
 m.load_state_dict(torch.load(root/'ckpt'/f'policy{seed}.pt',weights_only=False,map_location='cpu')['state'])
 return m.eval()
def heads():
 model.base=model.base.__class__('v9')
 return [model.load(t) for t in ('raw13','all13')]
class One:
 def __init__(self):
  self.router=policy(13);self.heads=heads();self.hist=History()
 def run(self,x,p,h,act,mid,az):
  assert len(x)==1
  data={}
  def choose(s):
   a,g,r,rank,u=self.router.choose(rounded(s))
   data.update(action=int(a[0]),accept=bool(g[0]),rates=r[0],rank=rank[0],utility=u[0])
   return a//2
  c,z,_=block(self.hist,x,p,h,act,mid,az,choose)
  m,sel=self.heads[data['action']%2]
  q=predict(m,rounded(c),rounded(z),p)
  data.update(activity=emit(p,q,sel['threshold']) if data['accept'] else p>=.5,q=q)
  return data
def records(job):
 if job=='fresh' or job=='ami':return json.load(open(root/'configs'/(job+'.json')))
 return cohort(job)
def key(job,r):return r['id'] if job=='fresh' else name(job,r)
def run(job):
 torch.set_num_threads(1)
 pols={seed:policy(seed) for seed in [13,42,73]}
 pair=heads()
 ctrl=json.load(open(root/'configs/fixed.json'))['arm']
 attention=Attention()
 attention.load_state_dict(torch.load('v9/ckpt/attn.pt',weights_only=False,map_location='cpu')['state'])
 for i,r in enumerate(records(job)):
  file=key(job,r)+'.npz';path=root/'results'/file
  if path.exists():continue
  with np.load((root if job in ('ami','fresh') else model.base)/'cache'/file) as zz:
   assert set(zz.files)=={'common','space','scout','p'}
   d={k:zz[k].astype('f') for k in zz.files}
  p=d['p'];s=d['scout'];common=d['common'];n=len(p);ii=np.arange(n)
  b=p>=.5
  hyp=dict(nemotron=b,tuned=p>=.36,conditional=emit(p,p,.38))
  a,g,rates,rank,u=pols[13].choose(s)
  # Replay control arms from common, action-independent state.
  arms=[]
  for j in range(4):
   m,t=pair[j%2]
   h=emit(p,predict(m,common,d['space'][:,j//2],p),t['threshold'])
   hyp['arm'+str(j)]=h;arms.append(h)
  allh=np.stack(arms,1)
  def gated(idx,accept=g):return np.where(accept[:,None,None],allh[ii,idx],b)
  hyp.update(route=gated(a),B_gate=gated(ctrl),risk_gate=gated(u.argmax(1)),attn_gate=gated(2*select(attention,d)+1),forced=allh[ii,a],B=arms[ctrl],
             rand_gate=gated(np.random.default_rng(i+13).integers(0,4,n)),B_raw_gate=gated(2),mask_gate=gated(2+a%2),mic_gate=gated(2*(a//2)+1))
  for seed in [42,73]:
   act,gate,*_=pols[seed].choose(s)
   hyp['route'+str(seed)]=gated(act,gate)
   hyp['B_gate'+str(seed)]=gated(ctrl,gate)
  prior=model.load('route13')[0].choose(s)[0]
  hyp['v9']=allh[ii,2*prior+1]
  atomic(path,**{'hyp_'+k:np.packbits(v,axis=2) for k,v in hyp.items()},action_route=a,accepted=g,utility=rank,rates=rates)
  if i%20==0:print(file,flush=True)
if __name__=='__main__':
 for job in sys.argv[1:]:run(job)
