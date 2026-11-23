"""Ref-ID upper bound. Charge each complete action once per clip even when two speakers use it."""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from .common import OLD, OUT
from .budget import ACTIONS


def solve(turns,cost,cap):
    options=list(cost.index)
    groups=sorted(set(zip(turns.case,turns.ground_truth_speaker)))
    links=[(i,j) for i,(case,_) in enumerate(groups) for j,(k,_) in enumerate(options) if case==k]
    n=len(options);size=n+len(links)
    bill=np.r_[cost.values,np.zeros(len(links))]
    gains=np.zeros(size);loss=np.zeros(size)
    independent=np.zeros((len(groups),size));paid=np.zeros((len(links),size))
    totals=turns.groupby(['case','ground_truth_speaker','action'])[['recovery_success','damage']].sum()
    for k,(i,j) in enumerate(links):
        case,who=groups[i];_,action=options[j]
        gains[n+k],loss[n+k]=totals.loc[(case,who,action)]
        independent[i,n+k]=1
        paid[k,n+k]=1;paid[k,j]=-1
    net=gains-loss
    ctl=[LinearConstraint(bill,0,cap),LinearConstraint(independent,0,1),LinearConstraint(paid,-np.inf,0)]
    kw=dict(integrality=np.ones(size),bounds=Bounds(0,1),options={'mip_rel_gap':0})
    r=milp(-net,constraints=ctl,**kw);assert r.success
    r=milp(bill,constraints=ctl+[LinearConstraint(net,round(-r.fun),round(-r.fun))],**kw);assert r.success
    x=np.rint(r.x)
    return dict(net=int(net@x),gain=int(gains@x),damage=int(loss@x),seconds=float(bill@x),
                paid_actions=int(x[:n].sum()),routed_speakers=int(x[n:].sum()))


if __name__=='__main__':
    t=pd.read_csv(OLD/'matched_turns.csv.gz').query("dataset=='notsofar' and action in @ACTIONS").copy()
    c=pd.read_csv(OLD/'matched_cost.csv').query("dataset=='notsofar' and action in @ACTIONS").copy()
    mca=c.action=='mca'
    c.loc[mca,'seconds']=c.loc[mca,'case'].map(pd.read_csv(OLD/'mca_charged_cost.csv').set_index('case').warm_component_seconds)
    check=t.groupby(['case','action'])[['recovery_success','damage']].sum().sort_index()
    cost=c.set_index(['case','action']).sort_index()
    assert np.array_equal(check.to_numpy(),cost[['gain','damage']].to_numpy())
    rows=[]
    for cap in [40,150,400,1000]:
        for m in [*ACTIONS,'dynamic']:
            allowed=cost if m=='dynamic' else cost[cost.index.get_level_values('action')==m]
            rows.append(dict(cap=cap,oracle=m,**solve(t,allowed.seconds,cap)))
    pd.DataFrame(rows).to_csv(OUT/'speaker_budget.csv',index=False)
