"""Post-hoc measured-cost four-action replay; no deployable oracle claim."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.spatial_channel_budget import multiple_choice_oracle, observed_pareto
from experiments.spatial_session_budget import ordered_selection, oracle_selection
from experiments.figures import plt, save


def main():
    root=Path('results/metrics/nsd_full_cohort')
    summary=json.loads((root/'summary.json').read_text())
    assert summary['recordings']==60
    frame=pd.concat([pd.read_csv('results/tables/spatial_channel_actions.csv'),
                     pd.read_csv('results/tables/nsd_full_sessions.csv')],ignore_index=True)
    frame=frame[frame.split=='test']
    profiles=['channel2','channel4','channel7','qualified_NSD']
    feature_root=Path('results/metrics/estimated_spatial_budget')
    features=pd.DataFrame(read_jsonl(feature_root/'features.jsonl')).query("split=='test'").sort_values('index')
    sessions=list(features.session)
    def matrix(key):
        return frame.pivot(index='session',columns='profile',values=key).reindex(index=sessions,columns=profiles).to_numpy()
    cost=matrix('additional_wall_seconds');gain=matrix('recovered_activity');damage=matrix('damage_utterances')
    assert cost.shape==(54,4) and np.isfinite(cost).all() and np.all(cost>0)
    assert np.isfinite(gain).all() and np.isfinite(damage).all()
    protocol=json.loads((feature_root/'protocol.json').read_text())
    common=json.loads((feature_root/'completion.json').read_text())['total_feature_wall_seconds']
    reserve=protocol['scheduler_reserve_seconds'];total=float(cost.max(axis=1).sum())
    den=summary['complementarity']['initial_misses'];assert den==301
    names=[f'fixed_{p}' for p in profiles]+['low_margin_channel7','low_margin_qualified_NSD',
        'oracle_dynamic','oracle_dynamic_no_damage']+[f'oracle_fixed_{p}' for p in profiles]+['random']
    rows=[];random_rows=[]
    for fraction in protocol['budget_fractions']:
        available=fraction*total;budget=0. if fraction==0 else available+common+reserve
        for policy in names:
            oracle=policy.startswith('oracle')
            for seed in protocol['random_seeds'] if policy=='random' else [None]:
                begin=time.perf_counter()
                if fraction==0:selected=[]
                elif policy.startswith('oracle_dynamic'):
                    selected=multiple_choice_oracle(cost,gain,damage,available,policy.endswith('no_damage'))
                elif policy.startswith('oracle_fixed_'):
                    j=profiles.index(policy.removeprefix('oracle_fixed_'))
                    selected=[(i,j) for i in oracle_selection(cost[:,j],gain[:,j],damage[:,j],available)]
                else:
                    if policy=='random':
                        rng=np.random.default_rng(seed);order=rng.permutation(54);actions=rng.integers(0,4,54)
                    elif policy.startswith('low_margin_'):
                        order=np.argsort(features.mean_margin.to_numpy(),kind='stable')
                        actions=np.full(54,profiles.index(policy.removeprefix('low_margin_')))
                    else:
                        order=np.arange(54);actions=np.full(54,profiles.index(policy.removeprefix('fixed_')))
                    selected=[(i,int(actions[i])) for i in ordered_selection(order,cost[np.arange(54),actions],available)]
                elapsed=time.perf_counter()-begin
                if not oracle:assert elapsed<=reserve
                charged=0. if fraction==0 else common+sum(cost[i,j] for i,j in selected)+(0. if oracle else elapsed)
                assert charged<=budget+1e-6
                recovered=int(sum(gain[i,j] for i,j in selected))
                row=dict(policy=policy,seed=seed,budget_fraction=fraction,budget_seconds=budget,
                    charged_additional_seconds=float(charged),selection_seconds=elapsed,selection_is_analysis_only=oracle,
                    recovered_activity=recovered,damage_utterances=int(sum(damage[i,j] for i,j in selected)),
                    recovery_recall=recovered/den,recovery_per_additional_second=recovered/charged if charged else None,
                    selected=[dict(session=sessions[i],action=profiles[j],seconds=float(cost[i,j])) for i,j in selected])
                (random_rows if policy=='random' else rows).append(row)
    write_jsonl('results/recovery_oracle/nsd_spatial_budget.jsonl',rows)
    write_jsonl('results/recovery_oracle/nsd_spatial_random.jsonl',random_rows)
    data=pd.DataFrame(rows);random=pd.DataFrame(random_rows);gaps=[]
    for fraction in protocol['budget_fractions']:
        g=data[data.budget_fraction==fraction];dynamic=g[g.policy=='oracle_dynamic'].iloc[0]
        fixed=g[g.policy.str.startswith('oracle_fixed_')]
        best=fixed.sort_values(['recovered_activity','damage_utterances','charged_additional_seconds'],ascending=[False,True,True]).iloc[0]
        gaps.append(dict(budget_fraction=fraction,budget_seconds=float(dynamic.budget_seconds),
            dynamic_oracle=int(dynamic.recovered_activity),best_fixed_oracle=int(best.recovered_activity),
            best_fixed_action=best.policy.removeprefix('oracle_fixed_'),
            action_choice_oracle_gap=int(dynamic.recovered_activity-best.recovered_activity)))
    assert all(r['action_choice_oracle_gap']>=0 for r in gaps)
    assert gaps[-1]['dynamic_oracle']==int(gain.max(axis=1).sum())
    pd.DataFrame(gaps).to_csv('results/tables/nsd_spatial_oracle_gap.csv',index=False)
    empirical=[r for r in rows+random_rows if not r['selection_is_analysis_only']]
    frontiers={kind:observed_pareto(items) for kind,items in [
        ('heuristic',empirical),('oracle',[r for r in rows if r['selection_is_analysis_only']])]}
    pd.DataFrame([dict(group=kind,**{k:v for k,v in r.items() if k!='selected'})
        for kind,items in frontiers.items() for r in items]).to_csv('results/tables/nsd_spatial_pareto.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.0));plotrows=[]
    for policy,color,label in [('fixed_channel7','#0072B2','Fixed spatial 7 ch'),
        ('fixed_qualified_NSD','#D55E00','Fixed NSD*'),('low_margin_qualified_NSD','#CC79A7','Low margin, NSD*'),
        ('oracle_dynamic','#222222','Dynamic oracle'),('oracle_dynamic_no_damage','#009E73','Oracle, no coverage damage')]:
        g=data[data.policy==policy]
        axes[0].plot(g.budget_seconds/60,100*g.recovery_recall,color=color,label=label,marker='o',ms=2.5)
        plotrows.extend(dict(panel='budget',**r) for r in g.drop(columns='selected').to_dict('records'))
    rg=random.groupby('budget_fraction');x=rg.budget_seconds.first()/60
    axes[0].plot(x,rg.recovery_recall.mean()*100,color='#888888',ls='--',label='Random, 50 seeds')
    axes[0].fill_between(x,rg.recovery_recall.quantile(.05)*100,rg.recovery_recall.quantile(.95)*100,color='#888888',alpha=.15,lw=0)
    plotrows.extend(dict(panel='random',budget_fraction=fraction,budget_seconds=float(g.budget_seconds.iloc[0]),
        recovery_recall=float(g.recovery_recall.mean()),seed_p05=float(g.recovery_recall.quantile(.05)),
        seed_p95=float(g.recovery_recall.quantile(.95)),seeds=len(g)) for fraction,g in rg)
    gap=pd.DataFrame(gaps)
    for key,color,label in [('dynamic_oracle','#222222','Choose recording + action'),('best_fixed_oracle','#0072B2','Choose recording; fixed action')]:
        axes[1].plot(gap.budget_seconds/60,gap[key],color=color,marker='o',ms=3,label=label)
    plotrows.extend(dict(panel='oracle_gap',**r) for r in gaps)
    axes[0].set(xlabel='Additional measured-time budget (min)',ylabel='Initial missed utterances recovered (%)')
    axes[1].set(xlabel='Additional measured-time budget (min)',ylabel='Recovered utterances (count)')
    for ax in axes:ax.grid(alpha=.16);ax.legend(frameon=False,fontsize=6,ncol=2,loc='lower left',bbox_to_anchor=(0,1.02))
    fig.tight_layout()
    save(fig,'nsd_spatial_compute_recovery',
        'Exploratory offline replay on 54 test recordings: one whole-recording action selected from statistical spatial refinement with 2/4/7 channels or the qualified NSD branch of the SC checkpoint (*), not four complete models. Budgets charge measured successful action costs, the entire shared audio-only margin-feature pass, and measured heuristic selection. Fixed means input-plan order, not physical chronology. Low-margin rules and 50 seeds are reused unchanged; random bands are seed percentiles, not population intervals. Both right-panel oracle curves use GT recording selection, isolating action-choice gain. Exact integer optima use minimum-damage/cost ties. Oracle solver time is retained as analysis overhead. Future costs are known in replay, failed-attempt time and feature startup are unmeasured, and ASR/FLOPs/deployed latency are not claimed.',pd.DataFrame(plotrows))
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.9));points=pd.DataFrame(empirical)
    axes[0].scatter(points.charged_additional_seconds/60,points.recovery_recall*100,color='#C4CBD0',s=7,alpha=.4)
    for kind,color,label in [('heuristic','#0072B2','Observed heuristic frontier'),('oracle','#222222','Observed oracle frontier')]:
        f=pd.DataFrame(frontiers[kind]);axes[0].plot(f.charged_additional_seconds/60,f.recovery_recall*100,color=color,
            marker='o',ms=3,drawstyle='steps-post',label=label)
    artist=axes[1].scatter(points.recovered_activity,points.damage_utterances,c=points.charged_additional_seconds/60,cmap='viridis',s=10,alpha=.6)
    bar=fig.colorbar(artist,ax=axes[1],pad=.03);bar.set_label('Added time (min)',fontsize=7);bar.solids.set_rasterized(False)
    axes[0].set(xlabel='Actual charged additional time (min)',ylabel='Initial missed utterances recovered (%)')
    axes[1].set(xlabel='Recovered utterances (count)',ylabel='Prior coverage damage (count; symlog)');axes[1].set_yscale('symlog',linthresh=10)
    axes[1].set_yticks([0,10,100,1000],labels=['0','10','100','1,000'])
    axes[0].legend(frameon=False,fontsize=6.4,loc='lower left',bbox_to_anchor=(0,1.02))
    for ax in axes:ax.grid(alpha=.16)
    fig.tight_layout()
    save(fig,'nsd_spatial_pareto_damage',
        'Observed cost–recovery frontiers of the evaluated four-action policy/grid choices; lower charged cost and higher recovery define non-dominance, without a damage constraint. This does not enumerate every feasible schedule. Oracle and non-oracle choices are separated. Right: all measured heuristic/random choices, including poor outcomes, with >=50%-to-<50% activity-coverage damage on a symlog scale linear below 10. This is activity damage, not lexical false recovery or acoustic hallucination. Repeated seeded choices are not independent population samples. The exact no-coverage-damage oracle is retained separately in the source results.',pd.DataFrame(
            [dict(group='measured_heuristic',**{k:v for k,v in r.items() if k!='selected'}) for r in empirical]+
            [dict(group=kind+'_frontier',**{k:v for k,v in r.items() if k!='selected'}) for kind,items in frontiers.items() for r in items]))
    result=dict(status='completed_four_action_component_budget_replay',recordings=54,parents=9,profiles=profiles,
        initial_misses=den,policy_rows=len(rows),random_rows=len(random_rows),oracle_gaps=gaps,
        full_budget_recording_oracle=int(gain.max(axis=1).sum()),per_utterance_union=summary['complementarity']['union_recovered'],
        midbudget=[r for r in rows if r['budget_fraction']==.5],analysis_sha256=digest(__file__),
        source_hashes={str(p):digest(p) for p in [Path('results/tables/spatial_channel_actions.csv'),Path('results/tables/nsd_full_sessions.csv'),feature_root/'features.jsonl',feature_root/'protocol.json']},
        limits=['Post-hoc on inspected test data; no learned policy or pristine holdout',
            'One whole-recording action, not utterance-specific switching','Original SC cost shared and separate',
            'Successful-cost replay excludes interrupted attempt and unmeasured feature startup',
            'No actual ASR recovery, full trained MCA, FLOPs or calibrated confidence claim'])
    (root/'budget_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='midbudget'},indent=2))


if __name__=='__main__':main()
