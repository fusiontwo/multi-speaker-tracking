"""Five-action measured-cost replay with an explicit audio-only quality rule."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.spatial_channel_budget import multiple_choice_oracle, observed_pareto
from experiments.spatial_session_budget import ordered_selection, oracle_selection
from experiments.figures import plt, save


def main():
    root=Path('results/metrics/nsd_initialized_spatial')
    summary=json.loads((root/'summary.json').read_text())
    profiles=['channel2','channel4','channel7','qualified_NSD','NSD_then_spatial']
    tables=[Path('results/tables')/name for name in ['spatial_channel_actions.csv','nsd_full_sessions.csv','nsd_initialized_spatial_sessions.csv']]
    frame=pd.concat([pd.read_csv(p) for p in tables],ignore_index=True).query("split=='test'")
    margin_root=Path('results/metrics/estimated_spatial_budget')
    quality_root=Path('results/metrics/channel_quality_replay')
    margins=pd.DataFrame(read_jsonl(margin_root/'features.jsonl')).query("split=='test'").sort_values('index')
    sessions=list(margins.session)
    quality=pd.DataFrame(read_jsonl(quality_root/'features.jsonl')).set_index('session').loc[sessions]
    def matrix(key):
        return frame.pivot(index='session',columns='profile',values=key).reindex(index=sessions,columns=profiles).to_numpy()
    cost,gain,damage=[matrix(key) for key in ['additional_wall_seconds','recovered_activity','damage_utterances']]
    assert cost.shape==(54,5) and np.isfinite(cost).all() and (cost>0).all()
    assert np.isfinite(gain).all() and np.isfinite(damage).all()
    old_protocol=json.loads((margin_root/'protocol.json').read_text())
    feature_cost=json.loads((margin_root/'completion.json').read_text())['total_feature_wall_seconds']
    feature_cost+=json.loads(Path('results/logs/channel_quality_replay_receipt.json').read_text())['elapsed_seconds']
    total=float(cost.max(1).sum());den=summary['complementarity']['initial_misses']
    fixed=pd.read_csv('results/tables/estimated_spatial_full_sessions.csv').query("split=='test'")
    sc_cost=float(fixed.initial_wall_seconds.sum());audio_seconds=float(fixed.audio_seconds.sum())
    policies=[f'fixed_{p}' for p in profiles]+['channel_quality','confidence_NSDS','random',
        'oracle_dynamic','oracle_dynamic_no_damage']+[f'oracle_fixed_{p}' for p in profiles]
    rows=[]
    for fraction in old_protocol['budget_fractions']:
        available=fraction*total
        budget=0. if fraction==0 else available+feature_cost+.1
        for policy in policies:
            oracle=policy.startswith('oracle')
            for seed in old_protocol['random_seeds'] if policy=='random' else [None]:
                begin=time.perf_counter()
                if fraction==0: selected=[]
                elif policy.startswith('oracle_dynamic'):
                    selected=multiple_choice_oracle(cost,gain,damage,available,policy.endswith('no_damage'))
                elif policy.startswith('oracle_fixed_'):
                    j=profiles.index(policy.removeprefix('oracle_fixed_'))
                    selected=[(i,j) for i in oracle_selection(cost[:,j],gain[:,j],damage[:,j],available)]
                else:
                    if policy=='random':
                        rng=np.random.default_rng(seed);order=rng.permutation(54);actions=rng.integers(0,5,54)
                    elif policy=='channel_quality':
                        order=np.arange(54);actions=np.array([profiles.index(q) for q in quality.choice])
                    elif policy=='confidence_NSDS':
                        order=np.argsort(margins.mean_margin.to_numpy(),kind='stable');actions=np.full(54,4)
                    else:
                        order=np.arange(54);actions=np.full(54,profiles.index(policy.removeprefix('fixed_')))
                    selected=[(i,int(actions[i])) for i in ordered_selection(order,cost[np.arange(54),actions],available)]
                elapsed=time.perf_counter()-begin
                if not oracle:assert elapsed<=.1
                charged=0. if fraction==0 else feature_cost+sum(cost[i,j] for i,j in selected)+(0. if oracle else elapsed)
                assert charged<=budget+1e-6
                recovered=int(sum(gain[i,j] for i,j in selected))
                rows.append(dict(policy=policy,seed=seed,budget_fraction=fraction,budget_seconds=budget,
                    charged_additional_seconds=float(charged),selection_seconds=elapsed,selection_is_analysis_only=oracle,
                    recovered_activity=recovered,damage_utterances=int(sum(damage[i,j] for i,j in selected)),
                    recovery_recall=recovered/den,recovery_per_added_second=recovered/charged if charged else None,
                    total_replay_RTF=(sc_cost+charged)/audio_seconds,
                    false_recovery_precision=None,additional_FLOPs=None,
                    selected=[dict(session=sessions[i],action=profiles[j],seconds=float(cost[i,j])) for i,j in selected]))
    write_jsonl('results/recovery_oracle/nsd_initialized_budget.jsonl',rows)
    data=pd.DataFrame(rows);gaps=[]
    for fraction,g in data.groupby('budget_fraction'):
        dynamic=g[g.policy=='oracle_dynamic'].iloc[0]
        best=g[g.policy.str.startswith('oracle_fixed_')].sort_values(
            ['recovered_activity','damage_utterances','charged_additional_seconds'],ascending=[False,True,True]).iloc[0]
        gaps.append(dict(budget_fraction=float(fraction),budget_seconds=float(dynamic.budget_seconds),
            dynamic_oracle=int(dynamic.recovered_activity),best_fixed_oracle=int(best.recovered_activity),
            best_fixed_action=best.policy.removeprefix('oracle_fixed_'),
            action_choice_gap=int(dynamic.recovered_activity-best.recovered_activity)))
    assert all(g['action_choice_gap']>=0 for g in gaps)
    empirical=[r for r in rows if not r['selection_is_analysis_only']]
    frontiers={name:observed_pareto(group) for name,group in [('heuristic',empirical),
        ('oracle',[r for r in rows if r['selection_is_analysis_only']])]}
    pd.DataFrame(gaps).to_csv('results/tables/nsd_initialized_budget_gap.csv',index=False)
    result=dict(status='completed_five_action_component_replay',recordings=54,parents=9,profiles=profiles,
        policy_rows=len(rows),shared_features_seconds=feature_cost,common_SC_seconds=sc_cost,
        oracle_gaps=gaps,quality_choices=quality.choice.value_counts().to_dict(),
        full_budget=[{k:v for k,v in r.items() if k!='selected'} for r in rows if r['budget_fraction']==1 and r['policy']!='random'],
        source_hashes={str(p):digest(p) for p in [*tables,quality_root/'features.jsonl',quality_root/'protocol.json',margin_root/'features.jsonl']},
        analysis_sha256=digest(__file__),full_A_to_E_complete=False,
        limits=['One action per whole recording; no deployed utterance candidate detector or streaming latency.',
            'Activity recovery only; ASR costs and lexical precision are not applicable to this activity-only replay.',
            'Temporal-energy contrast is an uncalibrated audio-only quality proxy, not known SNR.',
            'All policies are charged the same full additional feature pass; original SC costs are added to replay RTF.',
            'Historical action costs were measured in separate runs; new spatial execution overlaps CPU ASR work. Not an isolated controlled speed benchmark.',
            'Oracle uses GT reward/damage and known future costs; solver overhead is analysis-only.',
            'Unmeasured old feature-process startup, historical failed attempts, full FLOPs and device peak are not filled in.',
            'Test already inspected; this is exploratory replay, not untouched policy validation.'])
    (root/'budget_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.0));plot=[]
    styles=[('fixed_channel7','#0072B2','Fixed spatial7ch'),('fixed_NSD_then_spatial','#D55E00','Fixed NSD*→spatial'),
        ('channel_quality','#009E73','Energy-contrast choice'),('confidence_NSDS','#CC79A7','Low margin, NSD*→spatial'),
        ('oracle_dynamic','#222222','Dynamic oracle')]
    for policy,color,label in styles:
        g=data[data.policy==policy]
        axes[0].plot(g.budget_seconds/60,100*g.recovery_recall,color=color,label=label,marker='o',ms=2.5)
        plot.extend(dict(panel='policy',**r) for r in g.drop(columns='selected').to_dict('records'))
    random=data[data.policy=='random'].groupby('budget_fraction');x=random.budget_seconds.first()/60
    axes[0].plot(x,100*random.recovery_recall.mean(),color='#888888',ls='--',label='Random (50 seeds)')
    axes[0].fill_between(x,100*random.recovery_recall.quantile(.05),100*random.recovery_recall.quantile(.95),color='#888888',alpha=.15,lw=0)
    plot.extend(dict(panel='random',budget_fraction=float(fraction),budget_seconds=float(g.budget_seconds.iloc[0]),
        mean_recall=float(g.recovery_recall.mean()),p05=float(g.recovery_recall.quantile(.05)),p95=float(g.recovery_recall.quantile(.95))) for fraction,g in random)
    for name,color,label in [('heuristic','#0072B2','Observed heuristic frontier'),('oracle','#222222','Observed oracle frontier')]:
        g=pd.DataFrame(frontiers[name]);axes[1].plot(g.charged_additional_seconds/60,100*g.recovery_recall,
            color=color,marker='o',ms=3,drawstyle='steps-post',label=label)
        plot.extend(dict(panel='frontier',group=name,**{k:v for k,v in r.items() if k!='selected'}) for r in frontiers[name])
    axes[0].set(xlabel='Additional time budget (min)',ylabel='Initially missed activity recovered (%)')
    axes[1].set(xlabel='Charged additional time (min)',ylabel='Initially missed activity recovered (%)')
    for ax in axes:ax.grid(alpha=.16);ax.legend(frameon=False,fontsize=6,ncol=2,loc='lower left',bbox_to_anchor=(0,1.02))
    fig.tight_layout();save(fig,'nsd_initialized_compute_recovery',
        'Exploratory measured-cost replay over54 test recordings and five component actions. One whole-recording action is allowed. The quality heuristic chooses among 2/4/7 physical subsets using only 1 s temporal-energy contrast, not GT SNR; low-margin ordering reuses the frozen x-vector margin rule. Shared feature read/computation and measured heuristic selection are charged. Random bands are 5th–95th percentiles across 50 seeds. Right: observed nondominated grid choices, not all feasible policies. NSD* is a qualified checkpoint branch. Historical costs were measured in different runs, with new spatial execution overlapping CPU ASR; these curves are neither an isolated speed benchmark nor deployed end-to-end recovery. Oracle uses evaluation labels and known future costs.',pd.DataFrame(plot))
    fig,ax=plt.subplots(figsize=(4.2,2.9));points=pd.DataFrame(empirical)
    art=ax.scatter(points.recovered_activity,points.damage_utterances,c=points.charged_additional_seconds/60,cmap='viridis',s=12,alpha=.55)
    bar=fig.colorbar(art,ax=ax,pad=.03);bar.set_label('Added measured time (min)');bar.solids.set_rasterized(False)
    ax.set(xlabel='Correct activity recoveries (utterances)',ylabel='Lost prior coverage (utterances; symlog)')
    ax.set_yscale('symlog',linthresh=10);ax.grid(alpha=.16);fig.tight_layout()
    save(fig,'nsd_initialized_recovery_damage',
        'All evaluated fixed, audio-quality, low-margin and random scheduling choices in the five-action replay, including harmful choices. Damage means an initially >=50%-covered utterance falls below 50% with the original SC identity mapping frozen. This coverage event is not a label for duplicate speech, acoustic hallucination or wrong words. The symlog axis is linear below 10. Repeated seed/budget points are not independent population observations.',points.drop(columns='selected'))
    print(json.dumps({k:result[k] for k in ['status','quality_choices','oracle_gaps']},indent=2))


if __name__=='__main__':main()
