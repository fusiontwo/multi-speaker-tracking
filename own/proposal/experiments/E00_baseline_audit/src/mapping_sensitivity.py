"""Decompose condition effects and measure refitting gains on matched random subsets."""
from scipy.optimize import linear_sum_assignment
from study import MODELS, SEED, aligned, assignment, bounds, csv, draws, out, ratio
import pandas as pd
import numpy as np

data=aligned().reset_index(drop=True)
flags={'linguistic':data.linguistic_ambiguity_proxy.astype(bool),'spatial':data.spatial_ambiguity.astype(bool),'short':data.short_utterances.astype(bool)}
intervals=[];nulls=[]
for model in MODELS:
    pooled=data.groupby('meeting_id',sort=False)
    global_correct=pd.Series(False,index=data.index)
    for _,g in pooled:
        global_correct.loc[g.index]=g[model].map(assignment(g,model)).eq(g.speaker)&g[model+'_ok']
    for name,flag in flags.items():
        conditioned=pd.Series(False,index=data.index)
        for _,g in data.groupby(['meeting_id',flag]):
            conditioned.loc[g.index]=g[model].map(assignment(g,model)).eq(g.speaker)&g[model+'_ok']
        stats={}
        for group,mask in [('challenging',flag),('remaining',~flag),('all',pd.Series(True,index=data.index))]:
            rowmap=~(global_correct if group=='all' else conditioned)
            table=pd.DataFrame(dict(meeting=data.meeting_id,n=mask.astype(int),s=mask*data.duration,
                                    fixed_count=mask*data[model+'_err'],fixed_time=mask*data.duration*data[model+'_err'],
                                    whole_map=mask*data.duration*~global_correct,refit_map=mask*data.duration*rowmap)).groupby('meeting').sum()
            w=np.vstack([np.ones(len(table)),draws(table.index)])
            stats[group]={k:ratio(table[k],table.n if k=='fixed_count' else table.s,w) for k in ['fixed_count','fixed_time','whole_map','refit_map']}
        for comparison in ['all','remaining']:
            series={k:v-stats[comparison][k] for k,v in stats['challenging'].items()}
            transitions=[('time weighting','fixed_time','fixed_count'),('full mapping','whole_map','fixed_time'),('subset remapping','refit_map','whole_map')]
            series.update({label:series[new]-series[old] for label,new,old in transitions})
            for definition,effect in series.items():
                low,high=bounds(effect[1:])
                intervals.append(dict(model=model,group=name,comparison=comparison,definition=definition,
                                      challenging_n=flag.sum(),comparison_n=len(data) if comparison=='all' else (~flag).sum(),
                                      delta_pp=effect[0],low=low,high=high))
csv(pd.DataFrame(intervals),out(0)/'mapping_condition_decomposition.csv')

# Refit a fresh Hungarian mapping on random subsets with the same stratum sizes.
# Ground-truth speaker is an optional randomization stratum at scoring time only.
repetitions=2000
for label in ['meeting + duration tertile','meeting + duration tertile + identity']:
    rng=np.random.default_rng(SEED)
    totals={m:np.zeros((repetitions+1,3)) for m in ['Qwen','Astra']}
    movable=0;flexible_strata=0
    for _,g in data.groupby('meeting_id'):
        g=g.reset_index(drop=True)
        wanted=g.linguistic_ambiguity_proxy.astype(bool).to_numpy()
        bins=pd.qcut(g.duration,q=3,labels=False,duplicates='drop').fillna(0)
        groupers=[bins]+([g.speaker] if label.endswith('identity') else [])
        masks=np.zeros((repetitions+1,len(g)),bool)
        masks[0]=wanted
        for ix in g.groupby(groupers).indices.values():
            k=wanted[ix].sum()
            if k==0:
                continue
            if k==len(ix):
                masks[:,ix]=True
                continue
            movable+=len(ix);flexible_strata+=1
            chosen=np.argsort(rng.random((repetitions,len(ix))),axis=1)[:,:k]
            masks[np.arange(1,repetitions+1)[:,None],ix[chosen]]=True
        assert (masks.sum(1)==wanted.sum()).all()
        weighted=masks*g.duration.to_numpy()
        for model,counts in totals.items():
            full=g[model].map(assignment(g,model)).eq(g.speaker)&g[model+'_ok']
            valid=g[model+'_ok'].to_numpy()
            ref=pd.Categorical(g.speaker).codes;hyp=pd.Categorical(g[model]).codes
            nr=ref.max()+1;nh=hyp.max()+1
            cells=np.zeros((len(g),nr*nh))
            good=np.flatnonzero(valid)
            cells[good,ref[good]*nh+hyp[good]]=1
            matrices=(weighted@cells).reshape(-1,nr,nh)
            for i,matrix in enumerate(matrices):
                rr,cc=linear_sum_assignment(matrix,maximize=True)
                counts[i,0]+=matrix[rr,cc].sum()
            counts[:,1]+=weighted@full.to_numpy(dtype=float)
            counts[:,2]+=weighted.sum(1)
    for model,acc in totals.items():
        benefit=100*(acc[:,0]-acc[:,1])/acc[:,2]
        null=benefit[1:]
        low,high=np.quantile(null,[.025,.975])
        nulls.append(dict(model=model,strata=label,draws=repetitions,seed=SEED,movable_targets=movable,flexible_strata=flexible_strata,
                          observed_refit_gain_pp=benefit[0],null_mean=null.mean(),null_low=low,null_high=high,
                          upper_tail=(1+np.count_nonzero(null>=benefit[0]))/(1+len(null))))
null_table=pd.DataFrame(nulls)
ranked=null_table.sort_values('upper_tail')
adjusted=np.maximum.accumulate(ranked.upper_tail.to_numpy()*np.arange(len(ranked),0,-1))
null_table.loc[ranked.index,'holm_upper_tail']=np.minimum(adjusted,1)
csv(null_table,out(0)/'random_subset_remapping.csv')
