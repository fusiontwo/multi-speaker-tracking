"""Compare enrollment amounts on identical targets, seed, and language runtime."""
import pandas as pd
import numpy as np
from study import KEY, cluster, csv, out

dest = out(2)
primary = pd.read_csv(dest / 'language_predictions.csv', dtype={'dose': str}).assign(dataset='NOTSOFAR A', array=True)
external = pd.read_csv(dest / 'external/scored.csv', dtype={'dose': str}).assign(axis='count')
all_rows = pd.concat([primary, external[external.status.notna()]], ignore_index=True)
comparisons = []
support = []
for (dataset, axis, source), frame in all_rows.groupby(['dataset', 'axis', 'source']):
    baseline = frame[frame.dose.eq('1')]
    doses = ['2','3','5','10','all'] if axis == 'count' else ['3','5','10','20']
    for dose in doses:
        joined = baseline.merge(frame[frame.dose.eq(dose)], on=KEY+['seed'], validate='one_to_one', suffixes=('_one','_more'))
        support.append(dict(dataset=dataset,axis=axis,source=source,dose=dose,seed_decisions=len(joined),
                            targets=len(joined[KEY].drop_duplicates()),meetings=joined.meeting_id.nunique()))
        if not len(joined):
            continue
        assert joined.speaker_one.equals(joined.speaker_more)
        for model, label in [('prediction','Qwen'),('Spatial','Spatial'),('Acoustic','Acoustic')]:
            rows = joined[joined.array_one] if model == 'Spatial' else joined
            if rows.empty:
                continue
            one = rows[model+'_one'].ne(rows.speaker_one)
            more = rows[model+'_more'].ne(rows.speaker_more)
            if model == 'prediction':
                one |= rows.status_one.ne('ok')
                more |= rows.status_more.ne('ok')
            paired = rows[KEY].assign(one=one,more=more,gain=one.astype(float)-more.astype(float)).groupby(KEY).mean().reset_index()
            point, low, high = cluster(paired, paired.gain, np.ones(len(paired)))
            comparisons.append(dict(dataset=dataset,axis=axis,dose=dose,baseline='1',runtime_source=source,model=label,
                targets=len(paired),meetings=paired.meeting_id.nunique(),seed_decisions=len(rows),
                distinct_prompt_pairs=rows[['prompt_hash_one','prompt_hash_more']].drop_duplicates().shape[0],
                sae_one=100*paired.one.mean(),sae_more=100*paired.more.mean(),net_pp=point,
                low=low if paired.meeting_id.nunique()>1 else np.nan,high=high if paired.meeting_id.nunique()>1 else np.nan))
csv(pd.DataFrame(support),dest/'language_dose_support.csv')
columns=['dataset','axis','dose','baseline','runtime_source','model','targets','meetings','seed_decisions','distinct_prompt_pairs','sae_one','sae_more','net_pp','low','high']
csv(pd.DataFrame(comparisons,columns=columns), dest/'paired_dose_contrasts.csv')
