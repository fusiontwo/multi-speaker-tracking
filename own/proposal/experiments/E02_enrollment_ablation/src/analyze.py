from study import *
from language_results import predictions
dst=out(2);d=aligned();p=pd.read_csv(dst/'predictions.csv',dtype={'dose':str}).merge(d[KEY+['speaker']],on=KEY,validate='many_to_one')
p['condition']=p.axis+'-'+p.dose+'-seed'+p.seed.astype(str)
l=predictions(2);scored=l.merge(p[KEY+['speaker','Spatial','Acoustic','condition','axis','dose','seed']],on=KEY+['condition'],validate='one_to_one')
csv(scored,dst/'language_predictions.csv')
def summarise(g,axis,dose,cohort,models):
    result=[]
    for m in models:
        err=g[m].ne(g.speaker)
        if m=='prediction':err|=g.status.ne('ok')
        by=g.assign(error=err).groupby(KEY).error.mean().reset_index()
        if by.empty:continue
        rate,lo,hi=cluster(by,by.error,np.ones(len(by)))
        result.append(dict(axis=axis,dose=dose,cohort=cohort,model='Qwen' if m=='prediction' else m,n=len(by),seed_decisions=len(g),sae=rate,low=lo,high=hi))
    return result
rr=[]
for (ax,dose),g in scored.groupby(['axis','dose']):rr+=summarise(g,ax,dose,'identical scored L/S/V keys and seeds',['prediction','Spatial','Acoustic'])
for ax,grp in p.groupby('axis'):
    doses=set(grp.dose)
    common=grp.groupby(KEY).dose.nunique().eq(len(doses)); common=common[common].index
    for dose,g in grp.groupby('dose'):
        t=g.set_index(KEY);t=t[t.index.isin(common)].reset_index()
        rr+=summarise(t,ax,dose,'common coverage across observed doses',['Spatial','Acoustic'])
csv(pd.DataFrame(rr),dst/'matched_coverage.csv')
