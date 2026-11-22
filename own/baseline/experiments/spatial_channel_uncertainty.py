"""Paired parent-session uncertainty for measured channel-subset outcomes.

No resampling of correlated utterances as independent observations; all nine
test parents, including any zero-miss parent, enter every bootstrap draw pool.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import digest, read_jsonl


def paired_rates(numerators, denominators, draws=2000, seed=2026):
    """Ratio of sums, paired across metrics, with undefined draws disclosed."""
    num=np.asarray(numerators,dtype=float)
    den=np.asarray(denominators,dtype=float)
    if num.ndim!=2 or den.shape!=(len(num),) or not len(num):
        raise ValueError('Need one numerator vector and denominator per parent')
    if not np.isfinite(num).all() or not np.isfinite(den).all() or (den<0).any():
        raise ValueError('Finite values and nonnegative denominators required')
    if den.sum()==0:
        return dict(value=None,ci_low=None,ci_high=None,reason='No denominator support')
    value=(num.sum(0)/den.sum()).tolist()
    if len(num)<2:
        return dict(value=value,ci_low=None,ci_high=None,reason='One independent parent')
    rng=np.random.default_rng(seed)
    indices=rng.integers(len(num),size=(draws,len(num)))
    totals=den[indices].sum(1);valid=totals>0
    ratios=num[indices].sum(1)[valid]/totals[valid,None]
    lo,hi=np.quantile(ratios,[.025,.975],axis=0)
    return dict(value=value,ci_low=lo.tolist(),ci_high=hi.tolist(),draws=draws,
        undefined_zero_denominator_draws=int((~valid).sum()),seed=seed,
        scope='Paired percentile bootstrap over all parent sessions; conditional on nonzero denominator')


def main():
    root=Path('results/metrics/estimated_spatial_channels')
    source=Path('results/failure_analysis/spatial_channel_utterances.jsonl')
    frame=pd.DataFrame(read_jsonl(source));frame=frame[frame.split=='test']
    profiles=['channel2','channel4','channel7']
    reference=frame[frame.action=='channel7'].set_index('utterance_id')
    assert len(reference)==4479
    parents=sorted(reference.leakage_group.unique());assert len(parents)==9
    matrix=frame.pivot(index='utterance_id',columns='action',values='recovery_success').reindex(index=reference.index,columns=profiles)
    assert matrix.notna().all().all()
    v=matrix.to_numpy(bool);union=v.any(1)
    # Best fixed subset is selected once from the complete observed cohort.
    # Its interval is explicitly conditional on this post-hoc selection.
    fixed_index=int(np.argmax(v.sum(0)));fixed_name=profiles[fixed_index]
    numerators=pd.DataFrame({**{p:v[:,i].astype(int) for i,p in enumerate(profiles)},
        'oracle_union':union.astype(int),
        'union_minus_observed_best':union.astype(int)-v[:,fixed_index].astype(int),
        **{f'unique_{p}':(v[:,i]&(v.sum(1)==1)).astype(int) for i,p in enumerate(profiles)},
        'initial_misses':reference.initial_miss.to_numpy(int),
        'leakage_group':reference.leakage_group.to_numpy()})
    grouped=numerators.groupby('leakage_group').sum().reindex(parents)
    names=[c for c in grouped if c!='initial_misses']
    recovery=paired_rates(grouped[names],grouped.initial_misses)
    actions=pd.read_csv('results/tables/spatial_channel_actions.csv').query("split=='test'")
    by_parent=actions.groupby(['leakage_group','profile'])[['error_seconds','reference_speaker_seconds']].sum()
    errors=by_parent.error_seconds.unstack('profile').reindex(index=parents,columns=profiles)
    denominators=by_parent.reference_speaker_seconds.unstack('profile').reindex(index=parents,columns=profiles)
    np.testing.assert_allclose(denominators.to_numpy(),np.repeat(denominators.channel7.to_numpy()[:,None],3,axis=1))
    paired_der=paired_rates(errors.subtract(errors.channel7,axis=0),denominators.channel7)
    rows=[]
    for metric,labels,result in [('activity_recovery_rate',names,recovery),('DER_difference_vs7',profiles,paired_der)]:
        for i,label in enumerate(labels):
            rows.append(dict(metric=metric,action=label,value=result['value'][i],ci_low=result['ci_low'][i],
                ci_high=result['ci_high'][i],parents=len(parents),resamples=2000,
                undefined_resamples=result['undefined_zero_denominator_draws']))
    pd.DataFrame(rows).to_csv('results/tables/spatial_channel_paired_uncertainty.csv',index=False)
    result=dict(parents=parents,utterances=len(reference),initial_misses=int(reference.initial_miss.sum()),
        observed_best_fixed_action=fixed_name,recovery_metric_order=names,recovery=recovery,
        paired_DER_order=profiles,paired_DER_difference_vs7=paired_der,
        source_sha256=digest(source),action_table_sha256=digest('results/tables/spatial_channel_actions.csv'),
        analysis_sha256=digest(__file__),
        limitations=['Nine parent clusters only; conditional corpus uncertainty',
            'Best fixed subset selected from observed data, not independently validated; interval conditional on that choice',
            'Per-utterance oracle is GT-aware and ignores compute; not a deployable policy',
            'Simultaneous multiple-comparison coverage is not claimed'])
    (root/'paired_uncertainty.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
