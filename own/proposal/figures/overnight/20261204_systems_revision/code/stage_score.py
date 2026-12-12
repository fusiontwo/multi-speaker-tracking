"""Finite test-set tradeoffs for preregistered geometry families and development-selected operating points."""
from shared import *
import numpy as np,pandas as pd
from statistics_revision import fold
def main():
    d=pd.read_csv(DATA/'channel_trials.csv',dtype={'core':str,'expanded':str})
    t=pd.read_csv(DATA/'channel_stage_timings.csv')
    s=pd.read_csv(DATA/'condition_targets.csv')[KEY+['speaker']]
    dev=readj(RES/'development_route.json')
    rows=[];traces=[]
    for name,tt in t.groupby('policy'):
        if name.startswith('fixed'):k=end=int(name[-1]);delay=hist=0.
        elif name in dev:
            e=dev[name];k,end,delay,hist=[e[q] for q in ('k','end_k','delay','history')]
        else:
            stage,buffer=name.split('_');k,end=map(int,stage.split('to'));delay=.25;hist=.25 if buffer=='buffer' else 0.
        g=d[(d.core.str.len()==k)&(d.expanded.str.len()==end)&(d.delay==delay)&(d.history==hist)].merge(s,on=KEY,validate='one_to_one')
        assert len(g)==616
        timing=tt.merge(g[KEY+['pred']],on=KEY,suffixes=('','_expected'),validate='many_to_one')
        assert timing.pred.eq(timing.pred_expected).all()
        by=timing.groupby(KEY+['weight'],as_index=False).median(numeric_only=True)
        row=dict(policy=name,core=k,expanded=end,delay=delay,history=hist,errors=g.pred.ne(g.speaker).sum(),calls=g.request.sum(),n=len(g),meetings=g.meeting_id.nunique(),timed=len(by))
        for metric in ('cpu_ms','wall_ms','decision_cpu_ms'):
            row[metric],row[metric+'_lo'],row[metric+'_hi']=fold(by,by[metric]*by.weight,by.weight,scale=1)
        row['sae'],row['sae_lo'],row['sae_hi']=fold(g,g.pred.ne(g.speaker),1);rows.append(row)
        traces.append(g[KEY].assign(policy=name,err=g.pred.ne(g.speaker).astype(int)))
    rr=pd.DataFrame(rows);rr.to_csv(RES/'stage_performance.csv',index=False)
    flags=pd.concat(traces).pivot(index=KEY,columns='policy',values='err').reset_index();rr=rr.set_index('policy')
    # Expected SAE of a per-target randomized mixture, at the measured average CPU budget.
    # Choose the lower fixed-policy envelope retrospectively. Accuracy CI is conditional on measured costs.
    frontier=[];fn=[x for x in rr.index if x.startswith('fixed')]
    for n,a in rr.iterrows():
        if n in fn:continue
        options=[]
        for l in fn:
            for h in fn:
                x,y=rr.loc[l],rr.loc[h]
                if x.cpu_ms> a.cpu_ms+1e-10:continue
                if h==l:w=0
                elif y.cpu_ms>x.cpu_ms and y.cpu_ms>=a.cpu_ms:w=(a.cpu_ms-x.cpu_ms)/(y.cpu_ms-x.cpu_ms)
                else:continue
                options.append(((1-w)*x.sae+w*y.sae,l,h,w))
        if not options:continue
        error,l,h,w=min(options);diff=(1-w)*flags[l]+w*flags[h]-flags[n]
        gain,lo,hi=fold(flags,diff,1);g6,lo6,hi6=fold(flags,flags.fixed6-flags[n],1)
        frontier.append(dict(policy=n,cpu_ms=a.cpu_ms,sae=a.sae,fixed_low=l,fixed_high=h,prob_high=w,fixed_expected_sae=error,gain_pp=gain,low=lo,high=hi,gain_vs6=g6,vs6_low=lo6,vs6_high=hi6))
    pd.DataFrame(frontier).to_csv(RES/'stage_equal_cpu.csv',index=False)
if __name__=='__main__':main()
