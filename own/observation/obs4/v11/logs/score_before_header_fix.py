"""Reference-only process. All sums of duration are in 10 ms speaker frames."""
from pathlib import Path
import sys,csv,json
from evaluation.score import identity,mapped,annotation,reference,ordered,weakframe,blocks,linear_sum_assignment
from v9.prepare import cohort,name,base,np
def write(p,rows):
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def refs(job,r):
 index=None;ds=job
 if job=='n01':
  mask,y,ids=reference(272701,False)
  return y,mask,ids,weakframe('N01',None,mask,y)
 if job in ('shift','fresh'):
  with np.load((Path('v11') if job=='fresh' else base)/'cache'/(r['id']+'_ref.npz')) as z:
   y=z['y'];index=z['power'],z['meta'][[0,2]];ds='confirm'
 else:
  y=annotation(r)[0]
  if job=='crop':
   a=r['start']//160;y=y[a:a+2400]
 mask=np.ones(len(y),bool)
 return y,mask,r['spk'],weakframe(ds,index,mask,y)
def score(folder,job):
 rows=[];route=[];spk=[];conditions=[]
 four=folder.parent.name=='v11'
 if job in ('fresh','ami'):
  recs=json.load(open(Path('v11/configs')/(job+'.json')))
 else:recs=cohort(job)
 for r in recs:
  with np.load(folder/((r['id'] if job=='fresh' else name(job,r))+'.npz')) as z:
   h={k[4:]:np.unpackbits(z[k],axis=2).astype(bool) for k in z.files if k.startswith('hyp_')}
   gate=z['accepted'] if four else None;a=z['action_route'];u=z['utility'];rates=z['rates']
  y,mask,ids,(weak,gap,sep)=refs(job,r)
  assert 0<=len(a)*24-len(mask)<24
  b=ordered(h['nemotron'],mask);ab=identity(y,b);old=mapped(y,b,ab)
  ref=y.sum(1);ov=ref>=2;bc=b.sum(1);tp=y&old;miss=y&~old
  exact=(tp.sum(1)==ref)&(bc==ref)
  eligible=(ref==2)&(bc==1)&tp.any(1)
  seen=np.vstack([np.zeros((1,y.shape[1]),bool),np.maximum.accumulate(old,axis=0)[:-1]])
  tick=np.flatnonzero(mask)//24
  def total(f):return np.bincount(tick,weights=f,minlength=len(a))
  good=total(np.ones(len(y)))==24
  pay=[]
  options=['arm0','arm1','arm2','arm3'] if four else ['A','B']
  for j,k in enumerate(options):
   v=ordered(h[k],mask);add=v&~b
   ok=(mapped(y,add,ab)&y).sum(1)
   bad=add.sum(1)-ok
   extra=(v.sum(1)-ref).clip(0)-(bc-ref).clip(0)
   pay.append(np.stack([total(t) for t in [ok,bad*exact,bad,extra]],1)/24)
  actual=np.stack(pay,1)
  utility=actual@np.array([1,-.25,-.12,-1])
  if four:
   utility=np.minimum(utility,actual[:,:,0]-actual[:,:,2])
  best=utility.argmax(1)
  h['ORACLE']=np.stack([h[k] for k in options],1)[np.arange(len(a)),best]
  h['ORACLE_skip']=np.where(utility.max(1)[:,None,None]>0,h['ORACLE'],h['nemotron'])
  if four:
   h['ORACLE_gate']=np.where(gate[:,None,None],h['ORACLE'],h['nemotron'])
   # Four-arm utility is a ranking score. Do not interpret it as a cardinal prediction.
   goodgate=good&gate
   selected=utility[np.arange(len(a)),a]
   fixed=utility[:,3]
   assert json.load(open('v11/configs/fixed.json'))['arm']==3
   gaps=utility.max(1)-utility.min(1)
   informative=(gaps>1e-7)&goodgate
   route.append(dict(**header,n=good.sum(),chosen=goodgate.sum(),different=informative.sum(),
    correct=((selected>=utility.max(1)-1e-7)&informative).sum(),win=((selected>fixed)&goodgate).sum(),
    loss=((selected<fixed)&goodgate).sum(),achieved=selected[goodgate].sum(),B=fixed[goodgate].sum(),
    oracle=utility[goodgate].max(1).sum(),oracle_skip=utility[good].max(1).clip(0).sum()))
  else:
   diff=utility[:,1]-utility[:,0];pred=u[:,1]-u[:,0]
   informative=(abs(diff)>1e-7)&good
   sel=utility[np.arange(len(a)),a]
   room=r.get('room',r['id'].split('S0')[0])
   header=dict(id=r['id'],room=room)
   rr=dict(**header,n=good.sum(),different=informative.sum(),correct=((pred*diff>0)&informative).sum(),
           b_chosen=a[good].sum(),win=((sel>utility[:,1])&good).sum(),loss=((sel<utility[:,1])&good).sum(),
           achieved=sel[good].sum(),B=utility[good,1].sum(),oracle=utility[good].max(1).sum(),oracle_skip=utility[good].max(1).clip(0).sum(),
           mae=abs(pred-diff)[good].sum(),zero_mae=abs(diff)[good].sum())
   for j,k in enumerate(['rec','set','false','extra']):
    rr['actual_'+k]=actual[good,:,j].mean(1).sum();rr['forecast_'+k]=rates[good,:,j].mean(1).sum()
   route.append(rr)
  dur=y.sum(0);active=dur>0;wk=weak.any(1)
  short=np.zeros_like(y)
  for j in range(len(ids)):
   for lo,hi in blocks(y[:,j]):
    if hi-lo<=25:short[lo:hi,j]=True
  for key,v in h.items():
   v=ordered(v,mask)
   al=identity(y,v);est=mapped(y,v,al);fixed=mapped(y,v,ab)
   k=v.sum(1);hits=(est&y).sum(1)
   m=(ref-k).clip(0);fa=(k-ref).clip(0);cn=np.minimum(ref,k)-hits;err=m+fa+cn
   rec=miss&fixed;damage=tp&~fixed;fp=(v&~b).sum()-rec.sum()
   assert fp>=0 and (cn>=0).all()
   iou=al[2]/np.maximum(1,dur[:,None]+v.sum(0)[None,:]-al[2])
   recalls=(est&y).sum(0)/np.maximum(1,dur)
   wprop=k[wk].sum()-((y&~weak&fixed)[wk]).sum()
   row=dict(**header,model=key,frames=len(y),ref=y.sum(),pred=k.sum(),err=err.sum(),miss=m.sum(),fa=fa.sum(),conf=cn.sum(),
    hits=hits.sum(),ov_n=ov.sum(),events=len(blocks(ov)),ov_ref=ref[ov].sum(),ov_err=err[ov].sum(),single_err=err[~ov].sum(),single_ref=ref[~ov].sum(),
    missed=miss.sum(),correct=tp.sum(),recovered=rec.sum(),damage=damage.sum(),fp=fp,net=rec.sum()-damage.sum()-fp,exact=exact.sum(),spoiled=(exact&(v!=b).any(1)).sum(),
    spk=active.sum(),lost=((recalls==0)&active).sum(),jer=active.sum()-iou[linear_sum_assignment(-iou)].sum(),strict=eligible.sum(),rescued=rec[eligible].sum(),
    seen=(seen&miss).sum(),seen_rec=(seen&rec).sum(),unseen=(~seen&miss).sum(),unseen_rec=(~seen&rec).sum(),short=short.sum(),short_hit=(short&fixed).sum(),
    weak=weak.sum(),weak_hit=(weak&fixed).sum(),weak_pred=wprop,weak_events=len(blocks(wk)),dual=(ref==2).sum(),both=((ref==2)&(hits==2)).sum(),
    count_err=abs(k-ref).sum(),swaps=int(any(not np.array_equal(x,z) for x,z in zip(al[:2],ab[:2]))))
   rows.append(row)
   for j in np.flatnonzero(active):
    spk.append(dict(id=r['id'],speaker=ids[j],model=key,n=dur[j],recall=recalls[j],recovered=rec[:,j].sum(),lost=damage[:,j].sum()))
   if wk.any():
    for field,values,bins in [('gap',gap,[0,3,6,12,18,24]),('angle',sep,[0,15,30,60,90])]:
     for low,high in zip(bins,bins[1:]+[np.inf]):
      use=wk&(values>=low)&(values<high)
      if use.any():conditions.append(dict(id=r['id'],model=key,field=field,lo=low,n=use.sum(),hit=(weak[use]&fixed[use]).sum(),change=r.get('change','')))
 folder=folder/job;folder.mkdir(exist_ok=True)
 for file,tab in [('paired',rows),('routing',route),('speakers',spk),('conditions',conditions)]:
  if tab:write(folder/(file+'.csv'),tab)
 aggregate(folder,rows,spk)
def aggregate(folder,rows,spk):
 models=list(dict.fromkeys(r['model'] for r in rows))
 final=[];mats={};ci=[]
 for model in models:
  z=[r for r in rows if r['model']==model]
  s={k:sum(r[k] for r in z).item() if isinstance(sum(r[k] for r in z),np.generic) else sum(r[k] for r in z) for k in list(z[0])[3:]}
  recall=sorted(r['recall'] for r in spk if r['model']==model)
  s.update(F1=2*s['hits']/(s['ref']+s['pred']),macro=np.mean(recall),worst=recall[0],bottom=np.mean(recall[:int(np.ceil(len(recall)*.1))]))
  for k,x,y in [('DER','err','ref'),('Miss','miss','ref'),('FA','fa','ref'),('Conf','conf','ref'),('JER','jer','spk'),('Ovl','ov_err','ov_ref'),('NonOvl','single_err','single_ref'),('Recovery','recovered','missed'),('Damage','damage','correct'),('Net','net','ref'),('SetDamage','spoiled','exact'),('Weak','weak_hit','weak'),('WeakP','weak_hit','weak_pred'),('Short','short_hit','short'),('Precision','hits','pred'),('Recall','hits','ref'),('Strict','rescued','strict'),('Seen','seen_rec','seen'),('Unseen','unseen_rec','unseen'),('Both','both','dual')]:
   s[k]=s[x]/s[y] if s[y] else None
  final.append(dict(model=model,records=len(z),**s))
  mats[model]=np.array([[r[k] for k in ['err','ref','net','recovered','fp']] for r in z])
 for level in ['id','room']:
  labels=np.array([r[level] for r in z]);values=np.unique(labels);n=len(values)
  if n<=1 or (level=='room' and n==len(z)):continue
  w=np.random.default_rng(411).multinomial(n,np.full(n,1/n),size=5000)@(values[:,None]==labels)
  for ctrl in models:
   x=mats['route'];y=mats[ctrl]
   for j,k in [(0,'DER'),(2,'Net')]:
    diff=x[:,j]-y[:,j];est=diff.sum()/x[:,1].sum()
    lo,hi=np.percentile((w@diff)/(w@x[:,1]),[2.5,97.5])
    ci.append(dict(unit=level,clusters=n,control=ctrl,metric=k,delta=est,lo=lo,hi=hi))
 write(folder/'summary.csv',final)
 if ci:write(folder/'paired_ci.csv',ci)
 print(folder,[(r['model'],round(r['DER']*100,4)) for r in final],flush=True)
if __name__=='__main__':
 for job in sys.argv[2:]:score(Path(sys.argv[1])/'results',job)
