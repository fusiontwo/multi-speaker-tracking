import numpy as np
from v12.infer import Step,rounded,preview,route,rate,value,emit
from v9.features import preview as fft_preview,detailed,spatial
import v13.infer as v13

class ContrastStep(Step):
    def __init__(self):
        self.m,self.sel=v13.load('full13');self.reset()
    def run(self,x,p,h,act,mid,az):
        assert len(x)==1
        z,mom,stats=fft_preview(x)
        c,mem,top,s=self.hist.common(p,h,act,mid,az,mom,stats)
        c=rounded(c)
        slot,valid,l,pre=preview(self.ref,p,c,rounded(s))
        t=self.sel['t']
        a,u=route(self.m,pre,l,valid,t)
        j=int(a[0])
        f=rounded(spatial(detailed(x,z,j),mem[:,j],top))
        cond=np.concatenate([pre[:,j],v13.detail(f,slot,*v13.competitor(c,slot))],-1)
        r=rate(self.m,cond,l)
        return dict(activity=emit(p,slot,valid,value(r),t),slot=slot,correct=r[...,0],excess=r[...,1],action=a,utility=u)

