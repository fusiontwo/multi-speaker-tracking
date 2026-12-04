"""Report matched external count ablations only when every dose and both seeds exist for a target."""
import json
from study import KEY,cluster,csv,np,out,pd
from language_results import predictions
dst=out(2)/'external'
if not (dst/'high_dose_panel_keys.json').exists():raise SystemExit(0)
keys=pd.DataFrame(json.loads((dst/'high_dose_panel_keys.json').read_text()),columns=['condition']+KEY)
s=keys.merge(pd.read_csv(dst/'scored.csv',dtype={'dose':str})[KEY+['condition','speaker','dataset','Acoustic','Spatial','array','seed','dose']],on=KEY+['condition'],validate='one_to_one')
local=predictions(2,'4b-control')
t=s.merge(local,on=KEY+['condition'],how='left',validate='one_to_one')
t['returned']=t.status.notna()
csv(t,dst/'high_dose_4b_rows.csv')
report=[]
for panel,doses in [('counts through 10',['1','2','3','5','10']),('including all prior',['1','2','3','5','10','all'])]:
    sub=t[t.dose.isin(doses)]
    count=sub.groupby(KEY).returned.sum()
    subset=sub[pd.MultiIndex.from_frame(sub[KEY]).isin(count[count.eq(2*len(doses))].index)]
    for corpus,d in [('pooled',subset),*list(subset.groupby('dataset'))]:
        for method in ['Qwen4Q','Acoustic','Spatial']:
            p=d if method!='Spatial' else d[d.array]
            if not len(p):continue
            err=p.prediction.ne(p.speaker)|p.status.ne('ok') if method=='Qwen4Q' else p[method].ne(p.speaker)
            wide=p.assign(err=err).pivot(index=KEY+['seed'],columns='dose',values='err').astype(float)
            for amount in doses:
                paired=wide[['1',amount]].copy() if amount!='1' else wide[['1']].copy()
                paired['gain']=wide['1']-wide[amount]
                by=paired.groupby(KEY).mean().reset_index()
                gain,low,high=cluster(by,by.gain,np.ones(len(by)))
                report.append(dict(coverage_panel=panel,dataset=corpus,model=method,dose=amount,targets=len(by),meetings=by.meeting_id.nunique(),seed_decisions=len(wide),
                                   sae=100*wide[amount].mean(),net_vs_one=gain,low=low if by.meeting_id.nunique()>1 else np.nan,
                                   high=high if by.meeting_id.nunique()>1 else np.nan,recovered=int((paired.gain>0).sum()),introduced=int((paired.gain<0).sum())))
if report:csv(pd.DataFrame(report),dst/'high_dose_4b_metrics.csv')
