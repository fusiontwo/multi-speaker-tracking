"""Estimate within-target enrollment effects with matched text, roster, and reference IDs."""
import json
import sqlite3
from study import KEY,aligned,cluster,csv,np,out,pd
dst=out(2)/'astra_dose'
if not (dst/'blind_sv_and_refs.csv').exists():raise SystemExit(0)
traces=pd.read_csv(dst/'blind_sv_and_refs.csv')
gold=aligned()[KEY+['speaker','split']]
decisions=[];metrics=[]
for checkpoint in ['4b-control','30b']:
    path=dst/('local_'+checkpoint+'.sqlite')
    if not path.exists():continue
    with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as db:
        rows=[dict(meeting_id=m,utterance_id=u,condition=c,prompt_hash=h,**json.loads(v))
              for m,u,c,h,v in db.execute('select * from responses')]
    if not rows:continue
    responses=pd.DataFrame(rows)
    h=traces.copy()
    h['condition']=np.where(h['count'].eq(3),'count3','count1_seed'+h.seed.astype(str))
    h=h.merge(responses,on=KEY+['condition','prompt_hash'],how='left',validate='many_to_one').merge(gold,on=KEY,validate='many_to_one')
    h['returned']=h.status.notna();h['wrong']=h.status.ne('ok')|h.answer.ne(h.speaker)
    h['checkpoint']=checkpoint;decisions.append(h)
    for split,t in [('all',h),*list(h.groupby('split'))]:
        done=t.groupby(KEY).returned.all()
        t=t[pd.MultiIndex.from_frame(t[KEY]).isin(done[done].index)]
        if not len(t):continue
        p=t.pivot(index=KEY+['seed'],columns='count',values='wrong').astype(float)
        p['gain']=p[1]-p[3]
        z=p.groupby(KEY).mean().reset_index()
        v,lo,hi=cluster(z,z.gain,np.ones(len(z)));ind=z.meeting_id.nunique()
        metrics.append(dict(split=split,checkpoint=checkpoint,n=len(z),meetings=ind,seed_pairs=len(p),one_sae=100*z[1].mean(),
                            three_sae=100*z[3].mean(),gain=v,low=lo if ind>1 else np.nan,high=hi if ind>1 else np.nan,
                            recovered_seed_decisions=int(p.gain.gt(0).sum()),introduced_seed_decisions=int(p.gain.lt(0).sum())))
if decisions:csv(pd.concat(decisions),dst/'local_scored.csv')
if metrics:csv(pd.DataFrame(metrics),dst/'local_metrics.csv')
