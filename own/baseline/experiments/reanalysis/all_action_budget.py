"""Measured recovery under whole-session charging for the enrollment-dependent MC action."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from experiments.reanalysis.census import OUT,read
from experiments.spatial_channel_budget import multiple_choice_oracle,observed_pareto
from experiments.spatial_session_budget import ordered_selection


def main():
    c=pd.read_csv(OUT/'matched_cost.csv')
    models=['channel1','spatialnet','mca','arraydps']
    stats=[]
    for row in c[c.action.eq('mca')].itertuples():
        m=read(OUT/'matched'/f'{row.case:02}_mca.json')
        base=Path('results/metrics/notsofar_challenge_sc_nsd/test')/m['session']/m['recording']
        cached=m['dataset']=='notsofar' and (base/'complete.json').is_file()
        sc=m['sc_seconds'] if cached else 0.
        native=m['full_meeting_seconds']
        # One registered crop per recording. Charge elapsed whole meeting, including SC if precomputed.
        c.loc[c['case'].eq(row.case)&c.action.eq('mca'),'seconds']=native+sc+row.asr_seconds
        stats.append(dict(case=row.case,session=m['session'],seconds=native,extra_cached_sc_s=sc,crop_asr_s=row.asr_seconds,
                          warm_component_seconds=native+sc+row.asr_seconds))
    assert len(stats)==36 and len(set(v['session'] for v in stats))==36
    pd.DataFrame(stats).to_csv(OUT/'mca_charged_cost.csv',index=False)
    rows=[]
    for dataset,part in c.groupby('dataset'):
        unstack=lambda k:part.pivot(index='case',columns='action',values=k)[models].to_numpy()
        t,g,d,fp=(unstack(k) for k in ['seconds','gain','damage','false'])
        assert np.isfinite(t).all()
        raw=part[part.action.eq('raw')].sort_values('case')
        overhead=raw.feature_s.sum();den=raw.initial_errors.sum()
        for frac in [0,.025,.05,.1,.25,.5,.75,1.]:
            cap=frac*t.max(axis=1).sum()
            for policy in [*models,'quality','confidence','random','oracle dynamic',*['oracle '+v for v in models]]:
                for seed in (range(50) if policy=='random' else [2026]):
                    tick=perf_counter();n=len(t)
                    if cap==0:
                        pick=[]
                    elif policy.startswith('oracle'):
                        idx=list(range(4)) if policy=='oracle dynamic' else [models.index(policy.split()[-1])]
                        pick=[(i,idx[j]) for i,j in multiple_choice_oracle(t[:,idx],g[:,idx],d[:,idx],cap)]
                    else:
                        order=np.arange(n)
                        if policy=='random':
                            rng=np.random.default_rng(seed);order=rng.permutation(n);js=rng.integers(4,size=n)
                        elif policy=='quality':
                            js=np.where(raw.quality>0,0,1);order=np.argsort(-abs(raw.quality.to_numpy()),kind='stable')
                        elif policy=='confidence':
                            js=np.ones(n,dtype=int);order=np.argsort(raw.raw_conf,kind='stable')
                        else:
                            js=np.full(n,models.index(policy))
                        pick=[(i,js[i]) for i in ordered_selection(order,t[np.arange(n),js],cap)]
                    elapsed=perf_counter()-tick
                    limits=cap+overhead+.1 if cap else 0.
                    cost=sum(t[i,j] for i,j in pick)+(overhead if cap else 0.)+(elapsed if cap and not policy.startswith('oracle') else 0.)
                    assert cost<=limits+1.e-6
                    gain=sum(g[i,j] for i,j in pick);damage=sum(d[i,j] for i,j in pick);wrong=sum(fp[i,j] for i,j in pick)
                    rows.append(dict(dataset=dataset,policy=policy,oracle=policy.startswith('oracle'),seed=seed,fraction=frac,
                              budget_seconds=limits,initial_errors=den,recovered_activity=gain,damage_utterances=damage,
                              changed_still_wrong=wrong,recall=gain/den,precision=gain/(gain+wrong) if gain+wrong else None,
                              net=gain-damage,charged_additional_seconds=cost,net_per_second=(gain-damage)/cost if cost else None,
                              base_seconds=raw.seconds.sum(),selector_compute=elapsed,
                              selected=json.dumps([[int(raw.iloc[i]['case']),models[j]] for i,j in pick])))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'all_action_policies.csv.gz',index=False)
    pd.DataFrame([r for _,v in df.groupby(['dataset','oracle']) for r in observed_pareto(v.to_dict('records'))]).to_csv(OUT/'all_action_pareto.csv',index=False)


if __name__=='__main__':
    main()
