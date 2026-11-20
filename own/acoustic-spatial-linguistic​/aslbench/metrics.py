"""Exact interval DER, explicit normalization, and clustered uncertainty."""
import numpy as np
import jiwer
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_curve
from .common import normalize

def wer(ref,hyp):
    ref,hyp=normalize(ref),normalize(hyp)
    e=jiwer.process_words(ref,hyp)
    n=len(ref.split()); errors=e.substitutions+e.deletions+e.insertions
    return dict(wer=errors/n if n else None,n_words=n,errors=errors,
                substitutions=e.substitutions,deletions=e.deletions,insertions=e.insertions,hits=e.hits)

def diarization(ref,hyp,duration):
    """0 collar, overlap included, exact endpoint integration; no frame rounding."""
    rs=sorted({s['speaker'] for s in ref}); hs=sorted({s['speaker'] for s in hyp})
    points=sorted({0.,float(duration)} | {max(0.,min(duration,float(s[k])))
                  for s in ref+hyp for k in ('start','end')})
    mid=(np.array(points[:-1])+np.array(points[1:]))/2; dt=np.diff(points)
    def activity(segs,spks):
        a=np.zeros((len(spks),len(mid)),bool)
        for s in segs: a[spks.index(s['speaker'])] |= (mid>=s['start']) & (mid<s['end'])
        return a
    r=activity(ref,rs); h=activity(hyp,hs); n=max(len(rs),len(hs))
    conf=np.zeros((n,n)); conf[:len(rs),:len(hs)]=(r*dt)@h.T
    ii,jj=linear_sum_assignment(-conf)
    mapping={hs[j]:rs[i] for i,j in zip(ii,jj) if i<len(rs) and j<len(hs) and conf[i,j]>0}
    correct=np.zeros(len(mid)); jers=[]; switches=0
    for i,j in zip(ii,jj):
        if i>=len(rs): continue
        inter=conf[i,j]; union=float((r[i]*dt).sum()+(h[j]*dt).sum()-inter) if j<len(hs) else float((r[i]*dt).sum())
        if union: jers.append(1-inter/union)
        if j<len(hs): correct+=r[i]&h[j]
        # ID switches between successive covered intervals of one reference speaker.
        last=None
        for t in np.where(r[i])[0]:
            active=np.where(h[:,t])[0]
            if len(active)==1:
                lab=int(active[0])
                if last is not None and lab!=last: switches+=1
                last=lab
    nr=r.sum(0); nh=h.sum(0); den=float((nr*dt).sum())
    miss=float((np.maximum(nr-nh,0)*dt).sum()); fa=float((np.maximum(nh-nr,0)*dt).sum())
    confusion=float(((np.minimum(nr,nh)-correct)*dt).sum())
    overlap=nr>=2; overlap_den=float((nr[overlap]*dt[overlap]).sum())
    return dict(der=(miss+fa+confusion)/den if den else None,
                miss=miss/den if den else None,false_alarm=fa/den if den else None,
                confusion=confusion/den if den else None,reference_speaker_seconds=den,
                miss_seconds=miss,fa_seconds=fa,confusion_seconds=confusion,
                jer=float(np.mean(jers)) if jers else None,mapping=mapping,
                n_reference_speakers=len(rs),n_hypothesis_speakers=len(hs),
                speaker_count_error=len(hs)-len(rs),id_switches=switches,
                overlap_speaker_recall=float((correct[overlap]*dt[overlap]).sum()/overlap_den) if overlap_den else None,
                overlap_total_seconds=float(dt[overlap].sum()),
                O_total=float(dt[overlap].sum()/duration) if duration else None,
                O_speech=float(dt[overlap].sum()/dt[nr>0].sum()) if np.any(nr>0) else None,
                collar_seconds=0,overlap_scored=True)

def verification(scores,labels,p_target=.01):
    scores=np.asarray(scores); labels=np.asarray(labels)
    if len(np.unique(labels))<2:return dict(eer=None,min_dcf=None)
    fpr,tpr,thr=roc_curve(labels,scores,drop_intermediate=False); fnr=1-tpr
    k=int(np.argmin(abs(fpr-fnr)))
    return dict(eer=float((fpr[k]+fnr[k])/2),
                min_dcf=float(np.min(p_target*fnr+(1-p_target)*fpr)/min(p_target,1-p_target)),
                min_dcf_p_target=p_target,threshold=float(thr[k]) if np.isfinite(thr[k]) else None)

def sisdr(ref,est):
    r=np.asarray(ref,dtype=np.float64); e=np.asarray(est,dtype=np.float64)
    r-=r.mean(); e-=e.mean()
    if np.dot(r,r)<1e-12 or np.dot(e,e)<1e-12:return None
    target=r*(np.dot(e,r)/(np.dot(r,r)+1e-12))
    return float(10*np.log10((np.dot(target,target)+1e-12)/(np.sum((e-target)**2)+1e-12)))

def best_scored_stream(scores):
    """An undefined (silent) stream cannot beat a scored speech estimate."""
    valid=[(score,i) for i,score in enumerate(scores) if score is not None]
    return max(valid)[1] if valid else 0

def quality(ref,est,sr):
    from pystoi import stoi
    from pesq import pesq
    result={}
    for name,fn in [('stoi',lambda:stoi(ref,est,sr,extended=False)),
                    ('pesq',lambda:pesq(sr,ref,est,'wb' if sr==16000 else 'nb'))]:
        try:
            value=float(fn());result[name]=value if np.isfinite(value) else None
            if not np.isfinite(value):result[name+'_error']='nonfinite metric'
        except Exception as error:
            result[name]=None;result[name+'_error']=type(error).__name__+': '+str(error)
    return result

def paired_cluster_ci(rows,key,cluster,seed=20261116,repeats=2000):
    groups={}
    for r in rows:
        if r.get(key) is not None:groups.setdefault(str(r[cluster]),[]).append(r[key])
    values=np.array([np.mean(v) for v in groups.values()])
    if not len(values):return dict(mean=None,ci95=None,n_clusters=0)
    rng=np.random.default_rng(seed)
    boot=values[rng.integers(0,len(values),(repeats,len(values)))].mean(1)
    return dict(mean=float(values.mean()),ci95=np.quantile(boot,[.025,.975]).tolist() if len(values)>1 else None,
                n_clusters=len(values),unit='equal-weight cluster mean')
