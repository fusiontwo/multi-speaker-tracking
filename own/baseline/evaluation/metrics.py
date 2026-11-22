"""Transparent interval DER/JER and complementary metrics, not an official scorer replacement."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .intervals import by_speaker, merge, duration, intersect, subtract, activity_segments

def diarization(reference,hypothesis,uem,collar=0.,skip_overlap=False):
    if not uem:raise ValueError('Explicit UEM required')
    if collar<0:raise ValueError('negative collar')
    # Match dscore / NIST md-eval: +/- collar seconds at every boundary.
    exclusions=[[t-collar,t+collar] for u in reference for t in [u['start'],u['end']]] if collar else []
    rr0=by_speaker(reference,uem)
    if skip_overlap:exclusions += [[a,b] for a,b,s in activity_segments(rr0,uem) if len(s)>1]
    scored=subtract(uem,exclusions)
    rr={k:v for k,v in by_speaker(reference,scored).items() if v}
    hh={k:v for k,v in by_speaker(hypothesis,scored).items() if v}
    rkeys,hkeys=sorted(rr),sorted(hh)
    overlaps=np.array([[duration(intersect(rr[r],hh[h])) for h in hkeys] for r in rkeys],dtype=np.float64).reshape(len(rr),len(hh))
    ri,hi=linear_sum_assignment(-overlaps)
    mapping={hkeys[j]:rkeys[i] for i,j in zip(ri,hi) if overlaps[i,j]>0}
    events=[]
    combined={'r:'+r:v for r,v in rr.items()}|{'h:'+h:v for h,v in hh.items()}
    totals=dict(miss_seconds=0.,false_alarm_seconds=0.,confusion_seconds=0.,reference_speaker_seconds=0.)
    for a,b,active in activity_segments(combined,scored):
        rs={s[2:] for s in active if s.startswith('r:')};hs={s[2:] for s in active if s.startswith('h:')}
        correct=sum(mapping.get(h) in rs for h in hs); nr,nh=len(rs),len(hs);dt=b-a
        totals['reference_speaker_seconds']+=nr*dt
        totals['miss_seconds']+=max(nr-nh,0)*dt
        totals['false_alarm_seconds']+=max(nh-nr,0)*dt
        totals['confusion_seconds']+=(min(nr,nh)-correct)*dt
    den=totals['reference_speaker_seconds']
    for key,num in [('DER',sum(totals[k] for k in ['miss_seconds','false_alarm_seconds','confusion_seconds'])),('MI',totals['miss_seconds']),('FA',totals['false_alarm_seconds']),('CF',totals['confusion_seconds'])]:
        totals[key]=num/den if den else None
    # JER uses its own optimal IoU assignment (not DER's maximum overlap mapping).
    rd=np.array([duration(rr[k]) for k in rkeys]);hd=np.array([duration(hh[k]) for k in hkeys])
    unions=rd[:,None]+hd[None,:]-overlaps
    iou=np.divide(overlaps,unions,out=np.zeros_like(overlaps),where=unions>0)
    ir,ih=linear_sum_assignment(-iou)
    totals['JER']=1-float(iou[ir,ih].sum())/len(rr) if rr else None
    totals.update(reference_count=len(rr),predicted_count=len(hh),count_error=len(hh)-len(rr),
        count_absolute_error=abs(len(hh)-len(rr)),exact_count=len(hh)==len(rr),within_one=abs(len(hh)-len(rr))<=1,
        mapping=mapping,collar_seconds=collar,skip_overlap=skip_overlap,scored_uem=scored)
    return totals

def si_sdr(reference,estimate,zero_mean=True):
    r,e=np.asarray(reference,dtype=np.float64),np.asarray(estimate,dtype=np.float64)
    if r.shape!=e.shape or r.ndim!=1:raise ValueError('Aligned 1-D reference and estimate required')
    if zero_mean:r=r-r.mean();e=e-e.mean()
    norm=np.dot(r,r)
    if norm<=1e-12:raise ValueError('Silent reference has undefined SI-SDR')
    target=np.dot(e,r)/norm*r
    return float(10*np.log10((np.dot(target,target)+1e-12)/(np.dot(e-target,e-target)+1e-12)))

def word_errors(reference,hypothesis):
    # Token normalization must occur upstream and be recorded. No silent punctuation removal.
    r=reference.split();h=hypothesis.split();dp=list(range(len(h)+1))
    for i,a in enumerate(r,1):
        row=[i]
        for j,b in enumerate(h,1):row.append(min(row[-1]+1,dp[j]+1,dp[j-1]+(a!=b)))
        dp=row
    return dict(errors=dp[-1],reference_words=len(r),WER=dp[-1]/len(r) if r else None)

def angular_error(predicted_deg,reference_deg):
    return float(abs((predicted_deg-reference_deg+180)%360-180))

def cluster_bootstrap(rows,value_key,cluster_key='session',seed=2026,repetitions=2000):
    """95% percentile CI of utterance-weighted mean, resampling independent sessions."""
    groups={}
    for r in rows:
        if r.get(value_key) is not None:groups.setdefault(r[cluster_key],[]).append(float(r[value_key]))
    if not groups:return dict(mean=None,ci_low=None,ci_high=None,n=0,clusters=0)
    values=list(groups.values());sums=np.array([sum(x) for x in values]);ns=np.array([len(x) for x in values]);rng=np.random.default_rng(seed)
    mean=float(sums.sum()/ns.sum())
    if len(groups)<2:return dict(mean=mean,ci_low=None,ci_high=None,n=int(ns.sum()),clusters=len(groups))
    draws=rng.integers(0,len(groups),(repetitions,len(groups)));dist=sums[draws].sum(1)/ns[draws].sum(1)
    lo,hi=np.quantile(dist,[.025,.975]);return dict(mean=mean,ci_low=float(lo),ci_high=float(hi),n=int(ns.sum()),clusters=len(groups))
