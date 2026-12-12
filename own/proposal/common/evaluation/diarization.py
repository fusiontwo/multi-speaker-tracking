"""Exact time sweep over UEM, counted in speaker-seconds. Zero collar, overlap included."""
import numpy as np
from scipy.optimize import linear_sum_assignment
def score(ref,hyp,a,b):
    ref=[(max(a,x),min(b,y),s) for x,y,s in ref if min(b,y)>max(a,x)]
    hyp=[(max(a,x),min(b,y),s) for x,y,s in hyp if s and min(b,y)>max(a,x)]
    times=sorted({a,b}|{t for x,y,s in ref+hyp for t in (x,y)})
    names=sorted({s for *_,s in ref}); pred=sorted({s for *_,s in hyp})
    matrix=np.zeros((len(names),len(pred)));parts=[];miss=fa=conf=denom=0.
    for l,r in zip(times,times[1:]):
        refs={s for x,y,s in ref if x<r and y>l};hyps={s for x,y,s in hyp if x<r and y>l};dt=r-l
        for s in refs:
            for h in hyps:matrix[names.index(s),pred.index(h)]+=dt
        denom+=dt*len(refs);miss+=dt*max(0,len(refs)-len(hyps));fa+=dt*max(0,len(hyps)-len(refs));parts.append((dt,refs,hyps))
    i,j=linear_sum_assignment(-matrix);mapping={pred[k]:names[h] for h,k in zip(i,j)}
    recall={s:[0.,0.] for s in names};overlap=detected=0.
    for dt,refs,hyps in parts:
        matched={mapping.get(h) for h in hyps}&refs
        conf+=dt*(min(len(refs),len(hyps))-len(matched))
        for s in refs:recall[s][1]+=dt;recall[s][0]+=dt*(s in matched)
        if len(refs)>1:overlap+=dt;detected+=dt*(len(hyps)>1)
    return dict(reference=denom,miss=miss,false_alarm=fa,confusion=conf,der_seconds=miss+fa+conf,overlap=overlap,overlap_detected=detected),recall
