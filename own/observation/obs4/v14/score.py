"""GT-only evaluator. Native activity bits are authoritative; no FP16 threshold replay."""
from pathlib import Path
import json,sys
from v9.score import (ordered,identity,mapped,annotation,weakframe,blocks,np,
                      linear_sum_assignment,write,aggregate)
from v12.model import root
def references(job):
 if job=='ov30':
  for r in json.load(open('v14/ov30/ov30.json')):
   y=annotation(r)[0]
   yield r,np.ones(len(y),bool),y
 elif job.startswith('uma'):
  r=json.load(open(root/'uma/uma.json'))[0]
  file={'uma':'ref_valid','uma_lex':'lexical_valid','uma_uncut':'ref'}[job]
  with np.load(root/'uma'/(file+'.npz')) as f:
   yield r,f['mask'],f['y']
 else:
  manifest={'primary':'forced/holdout','segments':'holdout/holdout','css':'css/css'}[job]
  for r in json.load(open(root/(manifest+'.json'))):
   y=annotation(r)[0]
   yield r,np.ones(len(y),bool),y
def score(folder,job):
 rows=[];route=[];spk=[];conditions=[]
 for r,mask,y in references(job):
  header=dict(id=r['id'],room=r['room'])
  ids=r['spk']
  with np.load(folder/(r['id']+'.npz')) as z:
   h={k[4:]:np.unpackbits(z[k],axis=2).astype(bool) for k in z.files if k.startswith('hyp_')}
   a=z['action_route'];u=z['utility'];v=z['valid'];slot=z['slot']
   probabilities=z['rates'].astype('f')
  assert 0<=len(a)*24-len(mask)<24
  b=ordered(h['nemotron'],mask);ab=identity(y,b);old=mapped(y,b,ab)
  weak,gap,sep=weakframe('none',None,mask,y)
  ref=y.sum(1);ov=ref>=2;bc=b.sum(1);tp=y&old;miss=y&~old
  exact=(tp.sum(1)==ref)&(bc==ref)
  eligible=(ref==2)&(bc==1)&tp.any(1)
  seen=np.vstack([np.zeros((1,y.shape[1]),bool),np.maximum.accumulate(old,axis=0)[:-1]])
  tick=np.flatnonzero(mask)//24
  def total(f):return np.bincount(tick,weights=f,minlength=len(a))
  good=total(np.ones(len(y)))==24
  rewards=[]
  for k in ['A','B']:
   pred=ordered(h[k],mask);add=pred&~b
   ok=(mapped(y,add,ab)&y).sum(1)
   bad=add.sum(1)-ok
   extra=(pred.sum(1)-ref).clip(0)-(bc-ref).clip(0)
   rewards.append(total(ok-.35*bad-.65*extra-.25*bad*exact)/24)
  utility=np.stack(rewards,1)
  h['ORACLE']=np.where(utility.argmax(1)[:,None,None]==1,h['B'],h['A'])
  h['ORACLE_skip']=np.where(utility.max(1)[:,None,None]>0,h['ORACLE'],h['nemotron'])
  chosen=utility[np.arange(len(a)),a]
  if np.array_equal(h['fixed'],h['A']):fixed=utility[:,0]
  else:
   assert np.array_equal(h['fixed'],h['B']);fixed=utility[:,1]
  diff=np.ptp(utility,1)>1e-8;ties=u[:,0]==u[:,1]
  candidate=slot.reshape(-1)[:len(mask)][mask]
  support=v.reshape(-1)[:len(mask)][mask]
  hypothetical=candidate[:,None]==np.arange(8)
  positive=(mapped(y,hypothetical,ab)&y).any(1)
  prob=probabilities[np.arange(len(a)),a].reshape(-1,2)[:len(mask)][mask]
  route.append(dict(**header,n=good.sum(),ties=(ties&good).sum(),selected_B=a[good].sum(),
    different=(diff&good).sum(),untied=(diff&good&~ties).sum(),wins=((chosen>fixed)&good).sum(),
    losses=((chosen<fixed)&good).sum(),gain=chosen[good].sum(),fixed=fixed[good].sum(),oracle=utility[good].max(1).sum(),
    possible=support.sum(),forecast=prob[support,0].sum(),actual=positive[support].sum(),
    excess_pred=prob[support,1].sum(),excess_actual=(ref[support]<=bc[support]).sum(),
    unanchored=((ab[2][ab[0],ab[1]]==0)&(y.sum(0)[ab[0]]>0)).sum()))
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
if __name__=='__main__':
 for job in sys.argv[1:]:
  for ver in ('v14',):score(Path(ver)/'results',job)
