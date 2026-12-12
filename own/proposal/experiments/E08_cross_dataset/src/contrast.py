"""Pair the resampling of short and non-short speech within corpus."""
from study import *
rows=[]
def contrast(data, corpus, model):
    short=data.duration.le(.75); error=data[model].ne(data.speaker)
    if model=='Qwen' and 'Qwen_status' in data: error|=data.Qwen_status.ne('ok')
    z=data.assign(es=short&error,ns=short,el=~short&error,nl=~short).groupby('meeting_id')[['es','ns','el','nl']].sum()
    if z.ns.sum()==0 or z.nl.sum()==0:return
    w=draws(z.index);diff=ratio(z.es,z.ns,w)-ratio(z.el,z.nl,w);lo,hi=bounds(diff)
    s=100*z.es.sum()/z.ns.sum();l=100*z.el.sum()/z.nl.sum()
    rows.append(dict(dataset=corpus,model=model,meetings=len(z),n_short=int(z.ns.sum()),n_long=int(z.nl.sum()),short_sae=s,long_sae=l,
                     delta_pp=s-l,low=lo,high=hi,contributing_both=((z.ns>0)&(z.nl>0)).sum()))
for m in MODELS:contrast(aligned(),'NOTSOFAR A',m)
for label in ['cross','C']:
    data=pd.read_csv(out(8)/f'scored_{label}.csv',keep_default_na=False)
    for dataset,g in data.groupby('dataset'):
        contrast(g,dataset,'Acoustic')
        if g.sp_available.any():contrast(g[g.sp_available],dataset,'Spatial')
        sampled=g[g.Qwen_status.ne('')]
        if len(sampled):contrast(sampled,dataset,'Qwen')
csv(pd.DataFrame(rows),out(8)/'short_vs_long.csv')
