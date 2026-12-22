"""Validation-only selection for the posterior control and learned hard attention."""
from v9.fit import *
def select(m,d):
 with torch.no_grad():return m(torch.tensor(d['scout'])).argmax(1).numpy()
class Attention(nn.Module):
 def __init__(self):
  super().__init__()
  self.register_buffer('mu',torch.zeros(100));self.register_buffer('sd',torch.ones(100))
  self.f=nn.Sequential(nn.Linear(100,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
 def forward(self,x):return self.f(((x-self.mu)/self.sd).clamp(-5,5)*1.).squeeze(2)
if __name__=='__main__':
 torch.set_num_threads(2);torch.manual_seed(13)
 d=pack(dataset('train','grow'));dev=dataset('dev',None)
 # Only the per-block loss differs between this selector and the paired effect router.
 n=len(d['p']);losses=np.empty((n,2),'f')
 for j in [0,1]:
  ix=d['fold']==j
  m,_=load('fold'+str(j));p=d['p'][ix]
  for a in range(2):
   score=predict(m,d['common'][ix],d['space'][ix,a],p)
   valid=((p>=.5).sum(2,keepdims=True)==1)&(p<.5)&d['valid'][ix,:,None]
   bce=nnf.binary_cross_entropy(torch.tensor(score),torch.tensor(d['y'][ix]).float(),reduction='none').numpy()
   losses[ix,a]=(bce*valid).sum((1,2))/24
 m,sel=load('all13');act=[actions(z,m,sel['threshold']) for z in dev]
 selector=Attention();x=torch.tensor(d['scout']);y=torch.tensor(losses)
 selector.mu.copy_(x.mean((0,1)));selector.sd.copy_(x.std((0,1)).clamp(min=.005))
 opt=torch.optim.AdamW(selector.parameters(),lr=.002)
 best=-np.inf
 for epoch in range(24):
  for i in torch.randperm(n).split(512):
   loss=(selector(x[i]).softmax(1)*y[i]).sum(1).mean()
   opt.zero_grad();loss.backward();opt.step()
  scores=[float(value(z)[np.arange(len(z)),select(selector,dd)].mean()) for dd,z in zip(dev,act)]
  val=.25*scores[0]+.75*scores[1]
  if val>best:
   best=val;torch.save(dict(state=selector.state_dict(),epoch=epoch,score=val),base/'ckpt/attn.pt')
 fixed=.25*value(act[0]).mean(0)+.75*value(act[1]).mean(0)
 g=np.stack([grid(v,v['p']) for v in dev],1)
 obj=.75*g[:,1,0]+.25*g[:,0,0];obj[(g[:,:,1].max(1)>.005)|(np.arange(101)<1)]=-1
 control=dict(fixed=int(fixed.argmax()),scores=fixed.tolist(),conditional_posterior=float(obj.argmax()/100),attn=best)
 print(control)
 (base/'configs/control.json').write_text(json.dumps(control,indent=2))
