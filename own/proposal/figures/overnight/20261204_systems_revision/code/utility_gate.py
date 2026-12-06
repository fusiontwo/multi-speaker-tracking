"""Two-stage gain estimator. No current spatial features enter the call decision."""
from shared import *
import numpy as np,pandas as pd
from scipy.special import expit
from policies import make_meetings,data_for_fit,cfg
from utility import features
from statistics_revision import fold
def run():
    mw=make_meetings()['detected'];f=data_for_fit(mw)
    designs=readj(RES/'utility_design.json')
    def value(d,feat,out):
        m=next(x for x in designs if x['features']==feat and x['outcome']==out)
        x=(features(d,feat)-m['mu'])/m['sd'];return expit(np.column_stack([np.ones(len(x)),x])@m['coef'])
    raw=[]
    score=lambda d,feat:value(d,feat,'repair')-value(d,feat,'damage')
    dv=f[f.meeting_id.isin(cfg['development_meetings'])]
    pre=score(dv,'before_request');post=score(dv,'after_request');margin=dv.margin.to_numpy()
    qpublished=(margin<cfg['margin_threshold']).mean()
    configs=[]
    for q in [.05,.1,.25,.5,.75,1,'published']:
        budget=qpublished if q=='published' else q
        for met in ['voice margin','expected net gain']:
            cut=float((cfg['margin_threshold'] if q=='published' else np.quantile(margin,budget)) if met=='voice margin' else np.quantile(pre,1-budget))
            def gate(d):return np.ones(len(d),bool) if budget==1 else d.margin.to_numpy()<cut if met=='voice margin' else score(d,'before_request')>=cut
            req=gate(dv);cuts=[-1.,0,.02,.05,.1,.2]
            best=max(cuts,key=lambda t:((dv.gain.to_numpy()*(req&(post>=t))).sum(),-t))
            configs.append(dict(budget=q,gate=met,pre_cut=cut,post_cut=best,decisions='development expected net gain sum; fewer vetoes break ties'))
            for mid in cfg['official_eval_meetings']:
                m=mw[mid];d=m.frame;ask=gate(d);allow=score(d,'after_request')>=best;v=d.voice.to_numpy();u=d.fusion.to_numpy();k=ask.sum();m.initialize_oracle()
                rr=np.random.default_rng(int(rankkey(mid)[:8],16));orders=np.argsort(rr.uniform(size=(100,len(v))),axis=1)
                methods=[('before + after',np.where(ask&allow,u,v)),('before only',np.where(ask,u,v)),('oracle',np.where(m.oracle(k),u,v))]
                for order in orders:
                    p=v.copy();p[order[:k]]=u[order[:k]];methods.append(('random',p))
                for method,p in methods:
                    common=m.coactive[m.ix,v,p];r=m.score(p);raw.append(dict(meeting_id=mid,gate=met,method=method,budget=q,n=len(v),calls=k,veto=(ask&~allow).sum() if method=='before + after' else 0,repaired=(m.credit[m.ix,p]-common).sum(),damaged=(m.credit[m.ix,v]-common).sum(),**r))
    df=pd.DataFrame(raw).groupby(['meeting_id','gate','method','budget'],as_index=False,sort=False).mean(numeric_only=True);df.to_csv(DATA/'utility_gate_meetings.csv',index=False)
    rows=[]
    for (gate,q),gp in df.groupby(['gate','budget'],sort=False):
        baseline=gp[gp.method=='before only'].set_index('meeting_id');null=gp[gp.method=='random'].set_index('meeting_id')
        for m,g in gp.groupby('method'):
            r=dict(gate=gate,budget=q,method=m,n=g.n.sum(),calls=g.calls.sum(),veto=g.veto.sum(),repaired_s=g.repaired.sum(),damaged_s=g.damaged.sum())
            for metric,num in [('der',g.der),('miss',g.miss),('conf',g.conf),('gain_vs_random',null.reindex(g.meeting_id).der.to_numpy()-g.der),('post_gain',baseline.reindex(g.meeting_id).der.to_numpy()-g.der)]:
                r[metric],r[metric+'_lo'],r[metric+'_hi']=fold(g,num,g.den)
            rows.append(r)
    writej(RES/'utility_gate_design.json',configs);pd.DataFrame(rows).to_csv(RES/'utility_gate_rates.csv',index=False)
if __name__=='__main__':run()
