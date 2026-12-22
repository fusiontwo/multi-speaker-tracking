"""M8. Fit separate conditional effects. Dev-only constrained checkpoint and abstention selection."""
from models.robust import *
from pathlib import Path
import json,time
from data.scenes import RAW
def domains(split):
 return [dict(np.load(RAW/f'teacher_{k}_{split}.npz')) for k in ('synth','real')]
def validate(utilities,dev,method):
 grid=[.001,.006,.011,.021,.041,.081,.121,.181,.261,.401,1.]
 choices=[]
 for threshold in grid:
  rows=[]
  for u,d in zip(utilities,dev):
   a=pick(u,threshold,method=='robust')
   val=d['rates'][np.arange(len(a)),a]*(a>=0)[:,None]
   rec,harm,fp,excess,_=val.mean(0).tolist()
   rows.append(dict(utility=rec-excess-.25*harm-.12*fp,harm=harm,rec=rec,fp=fp,service=float((a>=0).mean())))
  if max(v['harm'] for v in rows)<=.005:
   choices.append(dict(score=min(v['utility'] for v in rows),threshold=threshold,dev=rows))
 return max(choices,key=lambda r:r['score'])
def train():
 train,dev=domains('train'),domains('dev')
 then=time.monotonic()
 for seed in (13,42,73):
  torch.manual_seed(seed)
  model=Experts()
  x,y=[[torch.tensor(d[k]) for d in train] for k in ('obs','rates')]
  for j in range(2):
   model.mu[j]=x[j].mean(0);model.sd[j]=x[j].std(0).clamp(min=.003)
  opt=torch.optim.AdamW(model.parameters(),lr=.003)
  hist=[];best={k:-np.inf for k in ['robust','average']}
  for epoch in range(22):
   model.train();losses=[]
   for i,j in zip(*(torch.randperm(len(t)).split(256) for t in x)):
    opt.zero_grad()
    out=model(torch.cat([x[0][i],x[1][j]]))
    loss=nn.functional.binary_cross_entropy_with_logits(torch.cat([out[:len(i),0],out[len(i):,1]]),torch.cat([y[0][i],y[1][j]]))
    loss.backward()
    grad=nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
    opt.step();losses.append(loss.item())
   model.eval()
   u=[model.utilities(d['obs']) for d in dev]
   log=dict(epoch=epoch,loss=float(np.mean(losses)),grad=float(grad))
   for method in best:
    r=validate(u,dev,method)
    log[method]=r
    if r['score']>best[method]:
     best[method]=r['score']
     torch.save(dict(model=model.state_dict(),sel=r,epoch=epoch),f'checkpoints/{method}_{seed}.pt')
   hist.append(log)
  Path(f'logs/robust_{seed}.json').write_text(json.dumps(hist,indent=2))
  print(seed,best,time.monotonic()-then,flush=True)
if __name__=='__main__':train()
