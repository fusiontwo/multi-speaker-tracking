"""No reference transcripts enter deployable action selection."""
import numpy as np
import jiwer
from scipy.optimize import linear_sum_assignment
from .icsi import normalize

def errors(ref,hyp):
    ref,hyp=normalize(ref),normalize(hyp)
    e=jiwer.process_words(ref,hyp)
    n=len(ref.split())
    return dict(wer=(e.substitutions+e.deletions+e.insertions)/max(n,1),n_words=n,
        substitutions=e.substitutions,deletions=e.deletions,insertions=e.insertions,hits=e.hits,
        cer=jiwer.cer(ref,hyp),empty=int(not hyp),success=int((e.substitutions+e.deletions+e.insertions)/max(n,1)<=.2))

def activity(segments,duration,speakers=None,step=.01):
    speakers=speakers or sorted(set(s['speaker'] for s in segments))
    x=np.zeros((len(speakers),int(np.ceil(duration/step))),bool)
    for s in segments:
        if s['speaker'] in speakers:
            x[speakers.index(s['speaker']),max(0,int(s['start']/step)):min(x.shape[1],int(np.ceil(s['end']/step)))]=1
    return x,speakers

def diarization_metrics(ref,hyp,duration):
    r,rs=activity(ref,duration);h,hs=activity(hyp,duration)
    n=max(len(rs),len(hs));conf=np.zeros((n,n))
    conf[:len(rs),:len(hs)]=r.astype(float)@h.T
    a,b=linear_sum_assignment(-conf); mapping={hs[j]:rs[i] for i,j in zip(a,b) if i<len(rs) and j<len(hs) and conf[i,j]>0}
    correct=np.zeros(r.shape[1]); jers=[]; recalled50=0
    for i,j in zip(a,b):
        if i>=len(rs): continue
        inter=float(conf[i,j]);union=float(r[i].sum()+(h[j].sum() if j<len(hs) else 0)-inter)
        jers.append(1-inter/max(union,1))
        recalled50+=int(inter/max(float(r[i].sum()),1)>=.5)
        if j<len(hs): correct+=(r[i]&h[j])
    nr,nh=r.sum(0),h.sum(0);miss=np.maximum(nr-nh,0).sum();fa=np.maximum(nh-nr,0).sum();confusion=(np.minimum(nr,nh)-correct).sum()
    return dict(der=float((miss+fa+confusion)/max(nr.sum(),1)),jer=float(np.mean(jers)),
        speaker_inventory_recall=len(set(mapping.values()))/max(len(rs),1),mapping=mapping,
        speaker_inventory_recall_coverage50=recalled50/max(len(rs),1),
        missed_speaker_frames=int(miss),false_alarm_frames=int(fa),confusion_frames=int(confusion),
        collar_seconds=0,overlap_scored=True)

def vad_metrics(ref,pred,duration):
    r,_=activity(ref,duration);truth=r.any(0)
    hyp=np.zeros_like(truth)
    for s in pred: hyp[max(0,int(s['start']*100)):min(len(hyp),int(np.ceil(s['end']*100)))]=1
    tp=(truth&hyp).sum();p=tp/max(hyp.sum(),1);rec=tp/max(truth.sum(),1)
    return dict(precision=float(p),recall=float(rec),f1=float(2*p*rec/max(p+rec,1e-12)))

def sisdr(ref,est):
    r=np.asarray(ref,dtype=float);e=np.asarray(est,dtype=float);r=r-r.mean();e=e-e.mean()
    t=r*(np.dot(e,r)/(np.dot(r,r)+1e-12));return float(10*np.log10((np.dot(t,t)+1e-12)/(np.sum((e-t)**2)+1e-12)))

def budget_oracle(costs,gains,budget):
    """Exact cardinality optimum for binary recovery gains and one action/utterance.

    Choose cheapest successful action per failed utterance, then cheapest utterances.
    No pseudo-polynomial rounding or greedy weighted-WER approximation is used.
    """
    costs=np.asarray(costs);gains=np.asarray(gains)
    choice=np.argmin(np.where(gains>0,costs,np.inf),axis=1)
    c=np.where((gains>0).any(1),costs[np.arange(len(costs)),choice],np.inf)
    order=np.argsort(c,kind='stable');selected=[];spent=0.
    for i in order:
        if np.isfinite(c[i]) and spent+c[i]<=budget+1e-10:
            selected.append((int(i),int(choice[i])));spent+=float(c[i])
    return selected,spent

def cpwer(ref,words):
    """Concatenated minimum-permutation WER including unmatched-stream insertions."""
    rs=sorted(set(s['speaker'] for s in ref));hs=sorted(set(w.get('speaker','unassigned') for w in words))
    rt=[' '.join(s['text'] for s in sorted(ref,key=lambda s:s['start']) if s['speaker']==r) for r in rs]
    ht=[' '.join(w['word'] for w in sorted(words,key=lambda w:w['start']) if w.get('speaker','unassigned')==h) for h in hs]
    n=max(len(rs),len(hs));rt+=['']*(n-len(rt));ht+=['']*(n-len(ht))
    costs=np.zeros((n,n));details={}
    for i,r in enumerate(rt):
        for j,h in enumerate(ht):
            e=errors(r,h);costs[i,j]=e['substitutions']+e['deletions']+e['insertions'];details[i,j]=e
    a,b=linear_sum_assignment(costs)
    nwords=sum(len(normalize(s['text']).split()) for s in ref)
    per=[dict(speaker=rs[i],hyp_speaker=hs[j] if j<len(hs) else None,**details[i,j]) for i,j in zip(a,b) if i<len(rs)]
    return dict(cpwer=float(costs[a,b].sum()/max(nwords,1)),n_words=nwords,
        total_errors=int(costs[a,b].sum()),per_speaker=per,
        extra_stream_insertions=int(sum(costs[i,j] for i,j in zip(a,b) if i>=len(rs))))
