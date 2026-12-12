"""Keep per-speaker coverage, fixed-ID confusions and the paired meeting bootstrap draws."""
from study import *
dst=out(0);d=aligned();en=pd.read_csv(ROOT/'manifests/enrollment.csv')
persons=en[['meeting_id','speaker']].drop_duplicates();conf=[];rec=[];boot=[]
for m in MODELS+['Qwen4B']:
    z=d.copy();z['output']=z[m].where(z[m+'_ok'],'(invalid)')
    cf=z.groupby(['meeting_id','speaker','output']).agg(n=('output','size'),seconds=('duration','sum')).reset_index();cf['model']=m;conf.append(cf)
    x=z.groupby(['meeting_id','speaker']).agg(n=('duration','size'),seconds=('duration','sum'),errors=(m+'_err','sum')).reset_index()
    x=persons.merge(x,how='left').fillna({'n':0,'seconds':0,'errors':0});x['recall']=np.where(x.n>0,(x.n-x.errors)/x.n,np.nan);x['model']=m;rec.append(x)
    h=z.groupby('meeting_id').agg(n=('duration','size'),errors=(m+'_err','sum'))
    w=draws(h.index);boot.append(pd.DataFrame({'model':m,'draw':np.arange(len(w)),'sae':ratio(h.errors,h.n,w)}))
csv(pd.concat(conf),dst/'fixed_identity_confusions.csv');csv(pd.concat(rec),dst/'speaker_recall.csv');csv(pd.concat(boot),dst/'meeting_bootstrap.csv')
