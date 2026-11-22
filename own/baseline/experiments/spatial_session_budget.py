"""Measured-cost whole-recording reprocessing, explicitly an offline diagnostic."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from evaluation.io import read_jsonl,write_jsonl,digest
from experiments.figures import plt,save

ROOT=Path('results/metrics/estimated_spatial_budget')


def ordered_selection(order,cost,budget):
    selected=[];spent=0.
    for i in order:
        if spent+cost[i]<=budget+1e-9:
            selected.append(int(i));spent+=cost[i]
    return selected


def oracle_selection(cost,gain,damage,budget,damage_free=False):
    """Lexicographic integer optimum: maximum gain, minimum damage, then cost."""
    cost=np.asarray(cost);gain=np.asarray(gain);damage=np.asarray(damage);n=len(cost)
    if budget<0:return []
    upper=(damage==0).astype(float) if damage_free else np.ones(n)
    constraints=[LinearConstraint(cost,0,budget)]
    for objective,kind in [(-gain,'gain'),(damage,'damage'),(cost,'cost')]:
        result=milp(objective.astype(float),integrality=np.ones(n),bounds=Bounds(np.zeros(n),upper),
            constraints=constraints,options={'mip_rel_gap':0.})
        if not result.success:raise RuntimeError(f'Oracle solver did not certify optimum: {result.message}')
        x=np.rint(result.x).astype(int)
        if kind=='gain':constraints.append(LinearConstraint(gain,int(gain@x),int(gain@x)))
        if kind=='damage':constraints.append(LinearConstraint(damage,int(damage@x),int(damage@x)))
    assert cost@x<=budget+1e-6
    return list(np.flatnonzero(x))


def main():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    completion=json.loads((ROOT/'completion.json').read_text())
    assert completion['recordings']==60 and completion['features_sha256']==digest(ROOT/'features.jsonl')
    spatial=json.loads(Path('results/metrics/estimated_spatial_full/summary.json').read_text())
    assert spatial['recordings']==60
    frame=pd.read_csv('results/tables/estimated_spatial_full_sessions.csv')
    features=pd.DataFrame(read_jsonl(ROOT/'features.jsonl'))
    merged=frame.merge(features,on=['split','session'],validate='one_to_one')
    test=merged[merged.split=='test'].sort_values('index').reset_index(drop=True)
    assert len(test)==54
    cost=test.additional_wall_seconds.to_numpy();gain=test.recovered_activity.to_numpy();damage=test.damaged_previous_activity.to_numpy()
    # Charge the ENTIRE 60-recording feature pass, including its final IO, to every
    # nonzero test policy. This conservatively includes the six development inputs.
    common=completion['total_feature_wall_seconds'];reserve=protocol['scheduler_reserve_seconds']
    total=float(cost.sum());den=int(test.initial_misses.sum());rows=[];random_rows=[]
    for fraction in protocol['budget_fractions']:
        budget=0. if fraction==0 else common+reserve+fraction*total
        available=0. if fraction==0 else fraction*total
        for policy in ['chronological','low_cluster_margin','oracle_gain','oracle_gain_without_coverage_damage','random']:
            seeds=protocol['random_seeds'] if policy=='random' else [None]
            for seed in seeds:
                begin=time.perf_counter()
                if fraction==0:selected=[]
                elif policy.startswith('oracle'):
                    selected=oracle_selection(cost,gain,damage,available,policy.endswith('without_coverage_damage'))
                else:
                    if policy=='chronological':order=np.arange(len(test))
                    elif policy=='low_cluster_margin':order=np.argsort(test.mean_margin.to_numpy(),kind='stable')
                    else:order=np.random.default_rng(seed).permutation(len(test))
                    selected=ordered_selection(order,cost,available)
                elapsed=time.perf_counter()-begin
                oracle=policy.startswith('oracle')
                if not oracle:assert elapsed<=reserve
                action_seconds=float(cost[selected].sum())
                charged=0. if fraction==0 else common+action_seconds+(0. if oracle else elapsed)
                assert charged<=budget+1e-6
                new=int(gain[selected].sum());lost=int(damage[selected].sum())
                row=dict(policy=policy,seed=seed,budget_fraction=fraction,budget_seconds=budget,
                    charged_additional_seconds=charged,action_seconds=action_seconds,
                    shared_feature_seconds=0. if fraction==0 else common,
                    selection_seconds=elapsed,selection_is_analysis_only=oracle,
                    selected_recordings=len(selected),selected_sessions=list(test.iloc[selected].session),
                    recovered_activity=new,damage_utterances=lost,recovery_recall=new/den,
                    initial_misses=den,recovery_per_additional_second=new/charged if charged else None,
                    correct_speaker_time_gained=float(test.iloc[selected].gained_correct_seconds.sum()),
                    correct_speaker_time_lost=float(test.iloc[selected].lost_correct_seconds.sum()),
                    false_alarm_seconds_delta=float(test.iloc[selected].false_alarm_delta_seconds.sum()))
                (random_rows if policy=='random' else rows).append(row)
    write_jsonl('results/recovery_oracle/spatial_session_budget.jsonl',rows)
    write_jsonl('results/recovery_oracle/spatial_session_random.jsonl',random_rows)
    merged.to_csv('results/tables/spatial_session_actions.csv',index=False)
    random=pd.DataFrame(random_rows);allrows=pd.DataFrame(rows);plotted=[]
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.95))
    definitions=[('chronological','#656D78','Fixed input order'),('low_cluster_margin','#0072B2','Low cluster margin'),
        ('oracle_gain','#009E73','Oracle gain'),('oracle_gain_without_coverage_damage','#D55E00','Oracle, no coverage damage')]
    for policy,color,label in definitions:
        g=allrows[allrows.policy==policy]
        axes[0].plot(g.budget_seconds/60,100*g.recovery_recall,label=label,color=color,marker='o',ms=3)
        axes[1].plot(g.recovered_activity,g.damage_utterances,label=label,color=color,marker='o',ms=3)
        plotted.extend(dict(panel='policy',**r) for r in g.drop(columns=['selected_sessions']).to_dict('records'))
    grouped=random.groupby('budget_fraction',sort=True)
    x=grouped.budget_seconds.first()/60;y=100*grouped.recovery_recall.mean()
    lo=100*grouped.recovery_recall.quantile(.05);hi=100*grouped.recovery_recall.quantile(.95)
    axes[0].plot(x,y,label='Random (50 seeds)',color='#AA4499',ls='--')
    axes[0].fill_between(x,lo,hi,color='#AA4499',alpha=.12,lw=0)
    for fraction,g in grouped:
        plotted.append(dict(panel='random',budget_fraction=fraction,budget_seconds=float(g.budget_seconds.iloc[0]),
            recovery_recall=float(g.recovery_recall.mean()),seed_p05=float(g.recovery_recall.quantile(.05)),
            seed_p95=float(g.recovery_recall.quantile(.95)),n=len(g)))
    axes[0].set(xlabel='Additional measured-time budget (min)',ylabel='Initial missed utterances\nrecovered (%)')
    axes[1].set(xlabel='Recovered utterances (count)',ylabel='Previously covered utterances\ndamaged (count)')
    for ax in axes:ax.grid(alpha=.16)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=6.5,bbox_to_anchor=(.5,1.12))
    fig.tight_layout()
    save(fig,'spatial_session_compute_recovery',
        'Offline whole-recording reprocessing on all 54 LibriCSS test recordings (nine parent sessions). '
        'Each recording has one measured action: estimated-prior original spatial refinement. Budgets charge actual added per-recording computation, IO and VAD, the entire audio-only confidence feature pass, and measured heuristic selection time. Original SC cost is shared and reported separately. '
        'Low-margin prioritization uses only cached x-vector similarities and predicted clusters, with its definition frozen before this full-cohort analysis; it is not calibrated confidence. '
        'Oracle policies maximize activity recovery under measured future costs, with lexicographic minimum damage/cost ties; the second prohibits >=50%-to-<50% coverage damage but not every kind of harm. Oracle solver overhead is reported as analysis cost, not deployable processing. '
        'Random bands are 5th–95th percentiles over 50 fixed seeds, not population confidence intervals. Full spatial processing is the final budget endpoint. This is a post-hoc session allocation diagnostic, not utterance candidate detection, channel selection, a multi-model oracle or measured deployed latency.',pd.DataFrame(plotted))
    result=dict(status='completed_measured_cost_session_reprocessing_diagnostic',recordings=54,parents=9,
        initial_misses=den,full_action_recoveries=int(gain.sum()),full_action_damage=int(damage.sum()),
        all_action_seconds=total,shared_SC_seconds=float(test.initial_wall_seconds.sum()),
        conservatively_charged_feature_seconds=common,policy_rows=len(rows),random_rows=len(random_rows),
        protocol_sha256=digest(ROOT/'protocol.json'),analysis_sha256=digest(__file__),
        spatial_summary_sha256=digest('results/metrics/estimated_spatial_full/summary.json'),
        midbudget=[r for r in rows if r['budget_fraction']==.5],
        limitations=protocol['qualification'],false_recovery_precision=None,FLOPs=None)
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
