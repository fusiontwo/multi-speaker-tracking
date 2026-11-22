"""Measured-cost multiple-choice oracle: at most one subset per recording."""
from pathlib import Path
import itertools,json,time
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from evaluation.io import read_jsonl,write_jsonl,digest
from experiments.spatial_session_budget import ordered_selection,oracle_selection
from experiments.figures import plt,save


def observed_pareto(rows):
    """Observed 2-D non-dominance only: lower charged cost, higher activity gain."""
    ordered=sorted(rows,key=lambda r:(r['charged_additional_seconds'],-r['recovered_activity'],r['damage_utterances']))
    frontier=[];best=-1
    for row in ordered:
        if row['recovered_activity']>best:
            frontier.append(row);best=row['recovered_activity']
    return frontier


def multiple_choice_oracle(cost,gain,damage,budget,damage_free=False):
    cost=np.asarray(cost);gain=np.asarray(gain);damage=np.asarray(damage)
    assert cost.shape==gain.shape==damage.shape and cost.ndim==2
    n,k=cost.shape;m=n*k;c=cost.ravel();g=gain.ravel();d=damage.ravel()
    upper=(d==0).astype(float) if damage_free else np.ones(m)
    grouping=np.zeros((n,m))
    for i in range(n):grouping[i,i*k:(i+1)*k]=1
    constraints=[LinearConstraint(c,0,budget),LinearConstraint(grouping,0,1)]
    for objective,name in [(-g,'gain'),(d,'damage'),(c,'cost')]:
        result=milp(objective.astype(float),integrality=np.ones(m),bounds=Bounds(np.zeros(m),upper),
            constraints=constraints,options={'mip_rel_gap':0.})
        if not result.success:raise RuntimeError(result.message)
        x=np.rint(result.x).astype(int)
        if name=='gain':constraints.append(LinearConstraint(g,int(g@x),int(g@x)))
        if name=='damage':constraints.append(LinearConstraint(d,int(d@x),int(d@x)))
    assert c@x<=budget+1e-6 and (x.reshape(n,k).sum(1)<=1).all()
    return [tuple(map(int,ij)) for ij in np.argwhere(x.reshape(n,k))]


def main():
    root=Path('results/metrics/estimated_spatial_channels')
    assert json.loads((root/'summary.json').read_text())['additional_recordings']==120
    frame=pd.read_csv('results/tables/spatial_channel_actions.csv');frame=frame[frame.split=='test']
    features=pd.DataFrame(read_jsonl('results/metrics/estimated_spatial_budget/features.jsonl')).query("split=='test'")
    sessions=list(features.sort_values('index').session);profiles=['channel2','channel4','channel7']
    def matrix(key):return frame.pivot(index='session',columns='profile',values=key).reindex(index=sessions,columns=profiles).to_numpy()
    cost=matrix('additional_wall_seconds');gain=matrix('recovered_activity');damage=matrix('damage_utterances')
    assert np.isfinite(cost).all() and cost.shape==(54,3)
    den=int(frame[frame.profile=='channel7'].initial_misses.sum())
    features=features.set_index('session').loc[sessions]
    prior=json.loads(Path('results/metrics/estimated_spatial_budget/protocol.json').read_text())
    common=json.loads(Path('results/metrics/estimated_spatial_budget/completion.json').read_text())['total_feature_wall_seconds']
    total=float(cost.max(axis=1).sum());rows=[];random_rows=[]
    policy_names=[f'chronological_{p}' for p in profiles]+['low_margin_channel7','oracle_dynamic',
        'oracle_dynamic_no_damage']+[f'oracle_fixed_{p}' for p in profiles]+['random']
    for fraction in prior['budget_fractions']:
        budget=0. if fraction==0 else fraction*total+common+.1
        for policy in policy_names:
            seeds=prior['random_seeds'] if policy=='random' else [None]
            for seed in seeds:
                begin=time.perf_counter();available=fraction*total
                oracle=policy.startswith('oracle')
                if fraction==0:selected=[]
                elif policy.startswith('oracle_dynamic'):
                    selected=multiple_choice_oracle(cost,gain,damage,available,policy.endswith('no_damage'))
                elif policy.startswith('oracle_fixed'):
                    j=profiles.index(policy.replace('oracle_fixed_',''))
                    selected=[(i,j) for i in oracle_selection(cost[:,j],gain[:,j],damage[:,j],available)]
                else:
                    if policy=='random':
                        rng=np.random.default_rng(seed);order=rng.permutation(54);action=rng.integers(0,3,size=54)
                    elif policy=='low_margin_channel7':
                        order=np.argsort(features.mean_margin.to_numpy(),kind='stable');action=np.full(54,2)
                    else:
                        order=np.arange(54);action=np.full(54,profiles.index(policy.replace('chronological_','')))
                    selected=[(i,int(action[i])) for i in ordered_selection(order,cost[np.arange(54),action],available)]
                elapsed=time.perf_counter()-begin
                if not oracle:assert elapsed<=.1
                charged=0. if fraction==0 else common+sum(cost[i,j] for i,j in selected)+(0. if oracle else elapsed)
                assert charged<=budget+1e-6
                row=dict(policy=policy,seed=seed,budget_fraction=fraction,budget_seconds=budget,
                    charged_additional_seconds=float(charged),selection_seconds=elapsed,selection_is_analysis_only=oracle,
                    recovered_activity=int(sum(gain[i,j] for i,j in selected)),damage_utterances=int(sum(damage[i,j] for i,j in selected)),
                    selected=[dict(session=sessions[i],action=profiles[j],seconds=float(cost[i,j])) for i,j in selected])
                row['recovery_recall']=row['recovered_activity']/den
                (random_rows if policy=='random' else rows).append(row)
    write_jsonl('results/recovery_oracle/spatial_channel_budget.jsonl',rows)
    write_jsonl('results/recovery_oracle/spatial_channel_random.jsonl',random_rows)
    data=pd.DataFrame(rows);random=pd.DataFrame(random_rows);gaps=[]
    for fraction in prior['budget_fractions']:
        g=data[data.budget_fraction==fraction]
        dynamic=g[g.policy=='oracle_dynamic'].iloc[0]
        fixed=g[g.policy.str.startswith('oracle_fixed')]
        best=fixed.loc[fixed.recovered_activity.idxmax()]
        gaps.append(dict(budget_fraction=fraction,budget_seconds=float(dynamic.budget_seconds),
            dynamic_oracle=int(dynamic.recovered_activity),best_fixed_oracle=int(best.recovered_activity),
            best_fixed_action=best.policy.replace('oracle_fixed_',''),
            action_choice_oracle_gap=int(dynamic.recovered_activity-best.recovered_activity)))
    gap_frame=pd.DataFrame(gaps);gap_frame.to_csv('results/tables/spatial_channel_oracle_gap.csv',index=False)
    assert (gap_frame.action_choice_oracle_gap>=0).all()
    assert gaps[-1]['dynamic_oracle']==int(gain.max(axis=1).sum())
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.9));plotrows=[]
    for policy,color,label in [('chronological_channel2','#D55E00','Fixed 2 ch'),('chronological_channel4','#009E73','Fixed 4 ch'),
        ('chronological_channel7','#0072B2','Fixed 7 ch'),('low_margin_channel7','#882255','Low margin, 7 ch'),
        ('oracle_dynamic','#222222','Dynamic oracle')]:
        g=data[data.policy==policy]
        axes[0].plot(g.budget_seconds/60,100*g.recovery_recall,color=color,label=label,marker='o',ms=2.5)
        plotrows.extend(dict(panel='Policy',**r) for r in g.drop(columns=['selected']).to_dict('records'))
    group=random.groupby('budget_fraction');x=group.budget_seconds.first()/60
    axes[0].plot(x,group.recovery_recall.mean()*100,color='#AA4499',ls='--',label='Random')
    axes[0].fill_between(x,group.recovery_recall.quantile(.05)*100,group.recovery_recall.quantile(.95)*100,color='#AA4499',alpha=.12,lw=0)
    for key,color,label in [('dynamic_oracle','#222222','Choose recording + subset'),('best_fixed_oracle','#009E73','Choose recording; best fixed subset')]:
        axes[1].plot(gap_frame.budget_seconds/60,gap_frame[key],marker='o',ms=3,color=color,label=label)
    plotrows.extend(dict(panel='Oracle gap',**r) for r in gaps)
    axes[0].set(xlabel='Additional measured-time budget (min)',ylabel='Initial missed utterances\nrecovered (%)')
    axes[1].set(xlabel='Additional measured-time budget (min)',ylabel='Recovered utterances (count)')
    axes[0].legend(frameon=False,fontsize=6.3,ncol=3,loc='lower left',bbox_to_anchor=(0,1.02))
    axes[1].legend(frameon=False,fontsize=6,loc='lower left',bbox_to_anchor=(0,1.02))
    for ax in axes:ax.grid(alpha=.16)
    fig.tight_layout()
    save(fig,'estimated_spatial_channel_compute',
        'Matched measured-cost replay of spatial refinement with 2, 4 and 7 channels on 54 LibriCSS test recordings. At most one full-recording action is selected. Fixed policies process recordings in the same input-plan index order (not inferred physical recording chronology); low-margin selection orders the 7-channel action by the frozen audio-only cluster statistic. Random bands span 5th–95th percentiles across 50 fixed seeds, not population intervals. Costs charge successful measured processing/IO/startup where available, the common warm feature pass and heuristic selection. '
        'Right: both policies use GT for optimal recording selection; allowing a different channel subset for each selected recording isolates the value of action choice from GT trigger selection. Exact integer optima use minimum-damage/cost tie breaks. Oracle solver time is retained separately as analysis cost. The no-coverage-damage oracle is also retained in the data. This is not an executable oracle, per-utterance scheduling, failure-inclusive latency, ASR recovery or full trained MCA reproduction.',pd.DataFrame(plotrows))
    empirical=[r for r in rows+random_rows if not r['selection_is_analysis_only']]
    oracle_rows=[r for r in rows if r['selection_is_analysis_only']]
    frontier=observed_pareto(empirical);oracle_frontier=observed_pareto(oracle_rows)
    pareto=[dict(group=group,**{k:v for k,v in r.items() if k!='selected'}) for group,items in
        [('heuristic',frontier),('oracle',oracle_frontier)] for r in items]
    pd.DataFrame(pareto).to_csv('results/tables/spatial_channel_observed_pareto.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.9))
    points=pd.DataFrame(empirical)
    axes[0].scatter(points.charged_additional_seconds/60,points.recovery_recall*100,s=7,color='#C4CBD0',alpha=.4,label='Measured heuristic/random choices')
    for group,items,color,label in [('heuristic',frontier,'#0072B2','Observed heuristic frontier'),
        ('oracle',oracle_frontier,'#222222','Observed oracle frontier')]:
        g=pd.DataFrame(items)
        axes[0].plot(g.charged_additional_seconds/60,g.recovery_recall*100,drawstyle='steps-post',marker='o',ms=3,color=color,label=label)
    artist=axes[1].scatter(points.recovered_activity,points.damage_utterances,c=points.charged_additional_seconds/60,
        cmap='viridis',s=12,alpha=.6,edgecolors='none')
    bar=fig.colorbar(artist,ax=axes[1],pad=.03);bar.set_label('Added time (min)',fontsize=7);bar.ax.tick_params(labelsize=6)
    # Keep the colorbar vector based in the standalone PDF/SVG bundle.
    bar.solids.set_rasterized(False)
    axes[0].set(xlabel='Actual charged additional time (min)',ylabel='Initial missed utterances\nrecovered (%)')
    axes[1].set(xlabel='Recovered utterances (count)',ylabel='Prior coverage damage\n(count; symlog scale)')
    axes[1].set_yscale('symlog',linthresh=10)
    axes[1].set_yticks([0,10,100,1000],labels=['0','10','100','1,000'])
    axes[0].legend(frameon=False,fontsize=6.2,loc='lower left',bbox_to_anchor=(0,1.02))
    for ax in axes:ax.grid(alpha=.16)
    fig.tight_layout()
    save(fig,'estimated_spatial_channel_pareto',
        'Empirical non-dominance of actually evaluated policies, plotted against actual charged successful work rather than the budget limit. The two-dimensional frontier minimizes cost and maximizes recovered activity; it does not constrain damage. Step lines connect retained measured choices and do not imply fractional recording actions. Oracle and non-oracle frontiers are kept separate. These are frontiers of the evaluated policy/grid choices, not an enumeration of every feasible schedule. Right: the same non-oracle choices show recovery versus utterances whose previously >=50% coverage falls below 50%, colored by actual cost. The damage axis is linear from 0 to 10 and logarithmic above 10, retaining the large two-channel damage without hiding small losses. Repeated seeded choices are not independent population samples. Coarse activity damage is not acoustic false recovery, word error, or a safety certificate.',pd.DataFrame([dict(group='measured_heuristic',**{k:v for k,v in r.items() if k!='selected'}) for r in empirical]+pareto))
    result=dict(status='completed_three_action_measured_budget_diagnostic',recordings=54,profiles=profiles,
        initial_misses=den,policy_rows=len(rows),random_rows=len(random_rows),oracle_gaps=gaps,
        observed_heuristic_pareto_points=len(frontier),observed_oracle_pareto_points=len(oracle_frontier),
        full_budget_best_recording_actions=int(gain.max(axis=1).sum()),
        per_utterance_union=int(json.loads((root/'summary.json').read_text())['complementarity']['union_recovered']),
        midbudget=[r for r in rows if r['budget_fraction']==.5],analysis_sha256=digest(__file__),
        action_table_sha256=digest('results/tables/spatial_channel_actions.csv'),
        limitations=['Whole-recording actions and post-hoc measured future costs','Only3fixed subsets of one statistical model',
        'Feature startup and failed-attempt costs unmeasured','Oracle solver is analysis-only','No ASR/FLOPs/acoustic false-recovery precision'])
    (Path('results/metrics/estimated_spatial_channels')/'budget_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='midbudget'},indent=2))


if __name__=='__main__':main()
