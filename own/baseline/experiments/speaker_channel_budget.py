"""Exact budgets for shared recording-level subset runs and speaker-specific output choice."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.figures import plt,save
from experiments.spatial_channel_budget import multiple_choice_oracle
from experiments.speaker_channel_choice import ACT,SOURCE

OUT=Path('results/metrics/speaker_channel_budget')
P=Path('results/metrics/estimated_spatial_channels/budget_summary.json')
COST=Path('results/tables/spatial_channel_actions.csv')
COMMON=Path('results/metrics/estimated_spatial_budget/completion.json')
SCOPES=('recording_speaker','utterance')
LABEL={'fixed':'Best fixed subset','dynamic':'One subset / recording','recording_speaker':'Subset / speaker','utterance':'Subset / utterance'}


def actions(group,unit):
    features=group[group.action.eq('channel2')].set_index('utterance_id')
    def values(key):
        x=group.pivot(index='utterance_id',columns='action',values=key).loc[features.index,ACT[1:]]
        return np.column_stack([np.zeros(len(x),dtype=int),x.to_numpy(int)])
    good=values('recovery_success');bad=values('damaged_previous_activity')
    if unit=='recording_speaker':
        keys=pd.factorize(features.ground_truth_speaker)[0]
        pooled=[np.zeros((keys.max()+1,4),dtype=int) for _ in range(2)]
        for a,v in zip(pooled,[good,bad]):np.add.at(a,keys,v)
    else:
        pooled=[good,bad]
    g,d=pooled
    results=[]
    for mask in range(1,8):
        allow=[0]+[a for a in range(1,4) if mask&(1<<(a-1))]
        # The integer multiplier makes recovery strictly more important than all possible damage.
        pick=np.take(allow,np.argmax((g*(len(features)+1)-d)[:,allow],axis=1))
        ix=np.arange(len(pick))
        results.append((int(g[ix,pick].sum()),int(d[ix,pick].sum()),allow[1:]))
    return results


def main():
    OUT.mkdir(exist_ok=True)
    prior=json.loads(P.read_text())['oracle_gaps']
    common=json.loads(COMMON.read_text())['total_feature_wall_seconds']
    raw=pd.read_json(SOURCE,lines=True,dtype={'ground_truth_speaker':str})
    frame=raw[raw.split.eq('test')]
    recorded=pd.read_csv(COST).query("split=='test'")
    price=recorded.pivot(index='session',columns='profile',values='additional_wall_seconds').sort_index().loc[:,ACT[1:]]
    if len(price)!=54 or set(frame.session)!=set(price.index):
        raise ValueError('Unexpected priced recording roster')
    # Count all purchased options, even if some are unused by hindsight playback.
    menu_cost=np.stack([sum(price.iloc[:,i].to_numpy() for i in range(3) if m&(1<<i)) for m in range(1,8)],axis=1)
    original=read_jsonl('results/recovery_oracle/spatial_channel_budget.jsonl')
    rows=[];certificates=[]
    for unit in SCOPES:
        menus=[actions(frame[frame.session.eq(session)],unit) for session in price.index]
        gain=np.array([[x[0] for x in row] for row in menus]);damage=np.array([[x[1] for x in row] for row in menus])
        for base in prior:
            frac=base['budget_fraction'];available=frac*price.max(axis=1).sum()
            begin=time.perf_counter()
            chosen=multiple_choice_oracle(menu_cost,gain,damage,available) if frac else []
            seconds=sum(menu_cost[i,j] for i,j in chosen)
            total=int(sum(gain[i,j] for i,j in chosen))
            lost=int(sum(damage[i,j] for i,j in chosen))
            charged=seconds+(common if frac else 0.)
            if charged>base['budget_seconds']+1e-6 or total<base['dynamic_oracle']:
                raise ValueError('Infeasible budget or non-nested oracle')
            rows.append(dict(fraction=frac,budget_s=base['budget_seconds'],policy=unit,recovered=total,damaged=lost,
                charged_s=charged,analysis_solver_s=time.perf_counter()-begin))
            certificates.append(dict(unit=unit,fraction=frac,selected=[dict(session=price.index[i],actions=[ACT[a] for a in menus[i][j][2]],
                seconds=menu_cost[i,j],recovered=int(gain[i,j]),damaged=int(damage[i,j])) for i,j in chosen]))
    for base in prior:
        f=base['budget_fraction'];data=[r for r in original if r['budget_fraction']==f]
        for name,keys in [('fixed',[r for r in data if r['policy'].startswith('oracle_fixed_')]),('dynamic',[r for r in data if r['policy']=='oracle_dynamic'])]:
            best=min(keys,key=lambda r:(-r['recovered_activity'],r['damage_utterances'],r['charged_additional_seconds']))
            rows.append(dict(fraction=f,budget_s=base['budget_seconds'],policy=name,recovered=best['recovered_activity'],
                damaged=best['damage_utterances'],charged_s=best['charged_additional_seconds'],analysis_solver_s=best['selection_seconds']))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'budgets.csv',index=False);write_jsonl(OUT/'purchase_ledger.jsonl',certificates)
    gains=table.pivot(index='fraction',columns='policy',values='recovered')
    if (gains.utterance<gains.recording_speaker).any():
        raise ValueError('Utterance oracle lost feasible solutions')
    fig,axes=plt.subplots(1,2,figsize=(6.7,2.75),layout='constrained')
    colors=['#65696C','#02768A','#B05A2B','#3F4B86']
    for label,color in zip(LABEL,colors):
        data=table[table.policy.eq(label)].sort_values('fraction')
        axes[0].plot(data.budget_s/60,data.recovered,marker='o',markersize=2.9,color=color,label=LABEL[label])
        axes[1].plot(data.budget_s/60,data.damaged,marker='o',markersize=2.9,color=color)
    for ax in axes:ax.set_xlabel('Additional time budget (min)');ax.grid(axis='y',color='.9',lw=.6)
    axes[0].set_ylabel('Initially missed turns recovered');axes[1].set_ylabel('Previously covered turns lost')
    axes[0].legend(fontsize=6.8,frameon=False)
    save(fig,'libricss_shared_subset_budget','Reference-based replay of 54 LibriCSS test recordings and 301 initial utterance misses. Multiple-choice optimization purchases any subset of the three measured full-recording runs. Every purchased run is charged in full once. Recovery is maximized first, damage minimized second and charged time minimized third. The two fine-grained oracles can choose bypass on individual speakers or turns and need reference information. Retrieval and speaker assignment for an online system are outside these oracle costs.',table)
    ref=gains.iloc[-1].to_dict()
    out=dict(parent_sessions=9,recordings=54,initial_misses=301,budgets=len(prior),full_budget={k:int(v) for k,v in ref.items()},
        additional_speaker_over_recording_at_full=int(ref['recording_speaker']-ref['dynamic']),
        maximum_additional_speaker_over_recording=int((gains.recording_speaker-gains.dynamic).max()),
        maximum_additional_utterance_over_speaker=int((gains.utterance-gains.recording_speaker).max()),
        input_sha256={str(p):digest(p) for p in [P,SOURCE,COST,COMMON]},code_sha256=digest(__file__),table_sha256=digest(OUT/'budgets.csv'),
        ledger_sha256=digest(OUT/'purchase_ledger.jsonl'),scope='Measured recording costs under original runtime conditions. Ground-truth granular choice and bypass, no lexical or deployability claim.')
    (OUT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
