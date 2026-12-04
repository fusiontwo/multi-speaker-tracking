from scipy.stats import spearmanr
from study import *
dst=out(6)
files=sorted((dst/'stability').glob('*.csv'))
if not files:raise SystemExit(0)
z=pd.concat([pd.read_csv(f) for f in files]);rows=[]
for (kind,seconds),g in z[z.kind.eq('crop')].groupby(['kind','seconds']):
    result=dict(kind=kind,seconds=seconds,n=len(g),meetings=g.meeting_id.nunique())
    for field in ['cosine_to_full','between_positions']:
        avg,lo,hi=cluster(g,g[field],np.ones(len(g)))
        result.update({field:avg/100,field+'_low':lo/100,field+'_high':hi/100})
    rows.append(result)
csv(pd.DataFrame(rows),dst/'embedding_stability.csv')
h=z[z.kind.eq('half')].merge(aligned()[KEY+['split','Acoustic_err']],on=KEY,validate='one_to_one')
res=[]
for split,g in h.groupby('split'):
    au,ap=rank_metrics(g.Acoustic_err,1-g.between_positions);res.append(dict(split=split,meetings=g.meeting_id.nunique(),n=len(g),auroc=au,auprc=ap,prevalence=g.Acoustic_err.mean(),spearman=spearmanr(g.Acoustic_err,1-g.between_positions).statistic))
csv(pd.DataFrame(res),out(10)/'half_embedding_reliability.csv')
