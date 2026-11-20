"""Explicit full-stream accounting and diagnostic token-recovery metrics."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import normalize,score


def cpwer(reference,streams):
    """All words in all predicted streams count, including unmatched insertions."""
    rs=sorted(reference);hs=sorted(streams);n=max(len(rs),len(hs))
    if not n:return dict(cpwer=0.,errors=0,n_words=0,per_speaker=[],extra_stream_insertions=0)
    matrix=np.zeros((n,n));details={}
    for i in range(n):
        for j in range(n):
            s=score(reference[rs[i]] if i<len(rs) else '',streams[hs[j]] if j<len(hs) else '')
            details[i,j]=s;matrix[i,j]=s['errors']
    ii,jj=linear_sum_assignment(matrix);den=sum(len(normalize(t).split()) for t in reference.values())
    return dict(cpwer=float(matrix[ii,jj].sum()/max(den,1)),errors=int(matrix[ii,jj].sum()),n_words=den,
                per_speaker=[dict(speaker=rs[i],predicted_speaker=hs[j] if j<len(hs) else None,**details[i,j])
                             for i,j in zip(ii,jj) if i<len(rs)],
                extra_stream_insertions=int(sum(matrix[i,j] for i,j in zip(ii,jj) if i>=len(rs))))


def token_recall(reference,hypothesis):
    """Ordered target-token recall, allowing competing words; not target WER or identity accuracy."""
    r=normalize(reference).split();h=normalize(hypothesis).split();dp=np.zeros(len(h)+1,dtype=int)
    for word in r:
        new=np.zeros_like(dp)
        for j,candidate in enumerate(h,1):
            new[j]=dp[j-1]+1 if word==candidate else max(dp[j],new[j-1])
        dp=new
    return float(dp[-1]/max(len(r),1))


def activity(segments,duration,step=.01):
    speakers=sorted({s['speaker'] for s in segments});x=np.zeros((len(speakers),int(np.ceil(duration/step))),bool)
    for s in segments:
        a=max(0,int(s['start']/step));b=min(x.shape[1],int(np.ceil(s['end']/step)))
        x[speakers.index(s['speaker']),a:b]=True
    return x,speakers


def diar_metrics(reference,predicted,duration,collar=0.):
    r,rs=activity(reference,duration);h,hs=activity(predicted,duration);valid=np.ones(r.shape[1],bool)
    if collar:
        for s in reference:
            for t in (s['start'],s['end']):valid[max(0,int((t-collar)*100)):min(len(valid),int(np.ceil((t+collar)*100)))]=False
    r=r[:,valid];h=h[:,valid];n=max(len(rs),len(hs));conf=np.zeros((n,n))
    conf[:len(rs),:len(hs)]=r.astype(float)@h.T
    ii,jj=linear_sum_assignment(-conf);correct=np.zeros(r.shape[1]);mapping={};coverage={}
    for i,j in zip(ii,jj):
        if i<len(rs):
            coverage[rs[i]]=float(conf[i,j]/max(r[i].sum(),1))
            if j<len(hs) and conf[i,j]>0:
                mapping[hs[j]]=rs[i];correct+=(r[i]&h[j])
    nr,nh=r.sum(0),h.sum(0);miss=np.maximum(nr-nh,0).sum();fa=np.maximum(nh-nr,0).sum();confusion=(np.minimum(nr,nh)-correct).sum()
    return dict(der=float((miss+fa+confusion)/max(nr.sum(),1)),missed_speaker_seconds=float(miss/100),
                false_alarm_speaker_seconds=float(fa/100),confusion_speaker_seconds=float(confusion/100),
                coverage=coverage,mapping=mapping,predicted_speakers=len(hs),reference_speakers=len(rs),
                inventory_recall_coverage50=sum(v>=.5 for v in coverage.values())/max(len(rs),1),
                collar_seconds=collar,overlap_scored=True,reference_time_note='estimated acoustic alignment')


def vad_coverage(vad,start,end):
    covered=sum(max(0,min(end,s['end'])-max(start,s['start'])) for s in vad)
    return float(min(1,covered/max(end-start,1e-12)))
