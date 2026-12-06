"""Hold the actual identities, tracks and inference calls fixed and restrict only output cardinality."""
from shared import *
from track_identity import Record,cfg,score,fold
from sparse_tracks import derive,step
import numpy as np,pandas as pd
def run():
    choice=readj(RES/'sparse_track_design.json')['chosen'];t=float(choice) if choice!='always' else np.inf;allrows=[];raw=[]
    for rec in readj(src(12)/'recordings.json'):
        if rec['meeting_id'] not in cfg['official_eval_meetings']:continue
        r=Record(rec);full,calls=derive(r,t);w=np.zeros((len(r.track_ids),len(r.roster)));recent=np.full(len(r.track_ids),-1)
        causal=[];oracle=[]
        for i,ids in enumerate(full):
            act=r.periods[i];s=r.seg[i];called=step(act,w,t,lambda:(r.v[i],(s['b']-s['a'])*r.margin[i]));assert called==calls[i]
            if called:recent[act[0]]=i
            active=sorted(act,key=lambda j:(-w[j].max(),-recent[j],r.track_ids[j]))
            causal.append([ids[act.index(active[0])]])
            credit={sp:sum(dt for dt,truth in r.pieces[i] if sp in truth) for sp in ids}
            oracle.append([max(ids,key=lambda sp:credit[sp])])
        for name,labels in [('multi',full),('one ID by track evidence',causal),('one ID best fixed-ID credit (oracle)',oracle)]:
            spans=[(s['a'],s['b'],who) for s,ids in zip(r.seg,labels) for who in ids]
            perm,_=score(r.ref,spans,r.a,r.b);allrows.append(dict(meeting_id=r.m,n=len(calls),voice=sum(calls),method=name,den=r.refseconds,der=perm['der_seconds'],**r.fixed(labels)))
            raw.extend(dict(meeting_id=r.m,segment=i,method=name,labels=' '.join(sp)) for i,sp in enumerate(labels))
    df=pd.DataFrame(allrows);df.to_csv(DATA/'projection_meetings.csv',index=False);pd.DataFrame(raw).to_csv(DATA/'projection_labels.csv.gz',index=False)
    base=df[df.method=='multi'].set_index('meeting_id');rates=[]
    for name,g in df.groupby('method'):
        b=base.reindex(g.meeting_id);r=dict(method=name,n=g.n.sum(),meetings=len(g),voice=g.voice.sum())
        for term,v in [('der',g.der),('fixed_error',g.fixed_error),('miss',g.miss),('fa',g.fa),('fixed_conf',g.fixed_conf),('extra_fixed_error',g.fixed_error-b.fixed_error.to_numpy()),('extra_der',g.der-b.der.to_numpy())]:
            r[term],r[term+'_lo'],r[term+'_hi']=fold(g,v,g.den)
        rates.append(r)
    pd.DataFrame(rates).to_csv(RES/'projection_rates.csv',index=False)
if __name__=='__main__':run()
