"""PCM-derived caches only. No GT used to compute action or threshold."""
from models.robust import Experts,pick,torch,np
from inference.replay import get_cache,apply
from data.scenes import RAW,atomic
import sys
def run(name):
 c,ch,*_=get_cache(name)
 out={}
 for seed in (13,42,73):
  for method in ('robust','average'):
   key=method+'_'+str(seed)
   pack=torch.load('checkpoints/'+key+'.pt',map_location='cpu',weights_only=False)
   m=Experts();m.load_state_dict(pack['model']);m.eval()
   u=m.utilities(c['obs']); a=pick(u,pack['sel']['threshold'],method=='robust')
   out[key+'_a']=a;out[key+'_u']=u
   out['prediction_'+key]=np.packbits(apply(c,ch,a)[0],axis=2)
   if method=='robust' and seed==13:
    for tag,k in [('fixed',2),('groupB',2+a%2)]:
     out['prediction_robust_'+tag]=np.packbits(apply(c,ch,np.where(a>=0,k,-1))[0],axis=2)
 atomic(RAW/f'robust_{name}.npz',**out)
if __name__=='__main__':
 for name in sys.argv[1:]:run(name)
