"""Use identical sampled meetings for the condition, complement and full cohort."""
import numpy as np
import pandas as pd
from study import MODELS,assignment,bounds,draws,ratio
def summarize(d,groups):
    mids=sorted(d.meeting_id.unique()); w=draws(mids)
    totalrows=[]
    for m in MODELS:
        ok=d[m+'_ok']; fixed=d[m+'_err']
        global_match=pd.Series(False,index=d.index)
        for mid,g in d.groupby('meeting_id'):
            global_match.loc[g.index]=g[m].map(assignment(g,m)).eq(g.speaker)&g[m+'_ok']
        for name,flag in groups.items():
            flag=np.asarray(flag,bool)
            if not flag.any():
                totalrows.append(dict(condition=name,model=m,n=0,meetings=0,seconds=0))
                continue
            sub=d[flag]
            refit=pd.Series(False,index=d.index)
            for _,g in sub.groupby('meeting_id'):
                refit.loc[g.index]=g[m].map(assignment(g,m)).eq(g.speaker)&g[m+'_ok']
            tmp=pd.DataFrame(dict(meeting_id=d.meeting_id,n=flag.astype(int),err=fixed*flag,nrest=(~flag).astype(int),erest=fixed*~flag,seconds=d.duration*flag,der=(~refit)*d.duration*flag,der_fullmap=(~global_match)*d.duration*flag,fixed_time=fixed*d.duration*flag))
            tab=tmp.groupby('meeting_id').sum().reindex(mids,fill_value=0)
            r=ratio(tab.err,tab.n,w);rest=ratio(tab.erest,tab.nrest,w);allrate=ratio(tab.err+tab.erest,tab.n+tab.nrest,w)
            point=100*sub[m+'_err'].mean()
            row=dict(condition=name,model=m,n=len(sub),meetings=sub.meeting_id.nunique(),meeting_speakers=len(sub[['meeting_id','speaker']].drop_duplicates()),seconds=sub.duration.sum(),sae=point,errors=int(sub[m+'_err'].sum()),delta_all=point-100*fixed.mean(),delta_rest=point-100*fixed[~flag].mean(),rest_sae=100*fixed[~flag].mean())
            for key,sims in [('sae',r),('delta_all',r-allrate),('delta_rest',r-rest)]:
                row[key+'_low'],row[key+'_high']=bounds(sims)
            for key in ['der','der_fullmap','fixed_time']:
                row[key]=100*tab[key].sum()/tab.seconds.sum()
                row[key+'_low'],row[key+'_high']=bounds(ratio(tab[key],tab.seconds,w))
            totalrows.append(row)
    return pd.DataFrame(totalrows)
