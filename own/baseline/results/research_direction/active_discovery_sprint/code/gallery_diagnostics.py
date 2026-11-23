"""Control for time, branch and gallery size in open-set discrimination. All fitting uses official dev."""
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from common import OUT,read,save,digest
from shared_gallery import labelled

MODELS={'context':['time','size','branch'],'context_voice':['time','size','branch','acoustic_score'],
        'context_space':['time','size','branch','spatial_score'],
        'context_both':['time','size','branch','acoustic_score','spatial_score']}

def inputs(stage):
    v=labelled(stage)
    v=v[v.source>=0].copy()
    v['size']=np.log1p(v.gallery_size)
    v['time']=np.log1p(v.block)/5
    return v

def fit():
    d=inputs('dev')
    d=d[d.session.isin(read(OUT/'frozen_rules.json')['fit_sessions'])]
    rules={}
    for name,cols in MODELS.items():
        m=LogisticRegression(C=1,max_iter=500,random_state=20261123).fit(d[cols],d.known)
        rules[name]=dict(columns=cols,coefficient=list(m.coef_[0]),intercept=float(m.intercept_[0]))
    save(OUT/'gallery_diagnostic_rules.json',dict(models=rules,train_sessions=sorted(d.session.unique()),n=len(d)))

def score(stage):
    d=inputs(stage)
    models=read(OUT/'gallery_diagnostic_rules.json')['models']
    for m,c in models.items():
        d[m]=expit(d[c['columns']].to_numpy()@np.array(c['coefficient'])+c['intercept'])
    methods=['acoustic_score','spatial_score','combined_score',*MODELS]
    out=[]
    for (co,sid,panel,branch),v in d.groupby(['cohort','session','panel','branch']):
        k=v.known.to_numpy();pos=k.sum();neg=len(v)-pos
        if not(pos and neg):continue
        r=dict(session=sid,cohort=co,panel=panel,branch=branch,pairs=pos*neg,known=pos,novel=neg)
        for m in methods:
            # Within the same meeting, 30 s gallery snapshot and branch, time/size/branch confounding is reduced.
            r[m]=(rankdata(v[m])[k].sum()-pos*(pos+1)/2)/(pos*neg)
        out.append(r)
    detail=pd.DataFrame(out);detail.to_csv(OUT/(stage+'_shared_matched_panels.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    totals=[]
    for (co,subset),v in d.assign(subset='all').groupby(['cohort','subset']):
        for label,w in [('all',v),('primary',v[v.branch==0]),('auxiliary',v[v.branch==1])]:
            if w.known.nunique()!=2:continue
            for m in methods:
                z=detail[detail.cohort==co]
                if label!='all':z=z[z.branch==(label=='auxiliary')]
                totals.append(dict(cohort=co,branch=label,score=m,known=w.known.sum(),novel=(~w.known).sum(),
                   auc=roc_auc_score(w.known,w[m]),ap_new=average_precision_score(~w.known,-w[m]),
                   comparable_panels=len(z),matched_pairs=z.pairs.sum(),
                   within_panel_auc=np.average(z[m],weights=z.pairs) if len(z) else None))
    pd.DataFrame(totals).to_csv(OUT/(stage+'_gallery_controls.csv'),index=False)
    d[['session','cohort','panel','branch','block','gallery_size','source','known',*methods]].to_csv(
        OUT/(stage+'_gallery_evaluation.csv.gz'),index=False,compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['fit','score']);p.add_argument('--split',default='dev');a=p.parse_args()
    if a.job=='fit':fit()
    else:score(a.split)
