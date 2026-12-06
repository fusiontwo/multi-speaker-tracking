"""Use Voice only on singleton tracks whose accumulated identity evidence is still insufficient."""
from shared import *
from track_identity import Record,score,cfg,fold
import numpy as np,pandas as pd
def step(active,weights,threshold,observation):
    need=False
    if len(active)==1:
        idx=active[0];best=np.sort(weights[idx])[-2:]
        need=weights[idx].max()==0 or best[-1]-best[-2]<threshold
        if need:
            who,weight=observation();weights[idx,who]+=weight
    return need
def derive(rec,threshold):
    w=np.zeros((len(rec.track_ids),len(rec.roster)));labels=[];called=[]
    for i,active in enumerate(rec.periods):
        z=rec.seg[i]
        trigger=step(active,w,threshold,lambda:(rec.v[i],(z['b']-z['a'])*rec.margin[i]))
        called.append(trigger);labels.append([rec.roster[np.argmax(w[j])] if w[j].max()>0 else 'anonymous_'+rec.track_ids[j] for j in active])
    return labels,called
def main():
    recs=readj(src(12)/'recordings.json');dev=[Record(r) for r in recs if r['meeting_id'] in cfg['development_meetings']];options=[]
    for threshold in [0,.05,.1,.25,.5,1,2,5,float('inf')]:
        errors=calls=0
        for rec in dev:
            labels,requests=derive(rec,threshold);errors+=rec.fixed(labels)['fixed_error'];calls+=sum(requests)
        options.append(dict(threshold=threshold,dev_errors=errors,dev_calls=int(calls)))
    # A predefined tolerable loss of half a percentage point of development reference time.
    allowed=options[-1]['dev_errors']+.005*sum(rec.refseconds for rec in dev)
    selected=min((row for row in options if row['dev_errors']<=allowed),key=lambda r:(r['dev_calls'],-r['threshold']))
    def label(t):return 'always' if not np.isfinite(t) else str(t)
    writej(RES/'sparse_track_design.json',dict(tolerance_pp=.5,dev_limit_seconds=allowed,chosen=label(selected['threshold']),grid=[dict(r,threshold=label(r['threshold'])) for r in options]))
    allrows=[];trace=[]
    for r in recs:
        if r['meeting_id'] not in cfg['official_eval_meetings']:continue
        rec=Record(r)
        for e in options:
            t=e['threshold'];labels,calls=derive(rec,t)
            if not np.isfinite(t):assert labels==rec.labels('independent vote',0)
            tracks=[(z['a'],z['b'],s) for z,ids in zip(rec.seg,labels) for s in ids];sc,_=score(rec.ref,tracks,rec.a,rec.b)
            allrows.append(dict(threshold=label(t),meeting_id=rec.m,n=len(calls),calls=sum(calls),den=rec.refseconds,der=sc['der_seconds'],**rec.fixed(labels)))
            if t in [selected['threshold'],np.inf]:
                for i,(q,ids) in enumerate(zip(calls,labels)):trace.append(dict(threshold=label(t),meeting_id=rec.m,segment=i,called=q,prediction=' '.join(ids)))
    z=pd.DataFrame(allrows);z.to_csv(DATA/'sparse_track_meetings.csv',index=False);pd.DataFrame(trace).to_csv(DATA/'sparse_track_decisions.csv.gz',index=False)
    base=z[z.threshold=='always'].set_index('meeting_id');rows=[]
    for t,g in z.groupby('threshold'):
        ref=base.reindex(g.meeting_id);r=dict(threshold=t,selected=t==label(selected['threshold']),calls=g.calls.sum(),n=g.n.sum(),meetings=len(g))
        for term,num,den in [('der',g.der,g.den),('fixed_error',g.fixed_error,g.den),('added_error',g.fixed_error-ref.fixed_error.to_numpy(),g.den),('miss',g.miss,g.den),('fa',g.fa,g.den),('call_pct',g.calls,g.n)]:
            r[term],r[term+'_lo'],r[term+'_hi']=fold(g,num,den)
        rows.append(r)
    pd.DataFrame(rows).to_csv(RES/'sparse_track_rates.csv',index=False)
if __name__=='__main__':main()
