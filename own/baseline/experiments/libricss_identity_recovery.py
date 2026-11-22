"""Test whether the same recovery actions work when new speaker IDs must align to predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluation.intervals import by_speaker,duration,intersect
from evaluation.io import digest,read_jsonl
from evaluation.metrics import diarization
from experiments.libricss_joint_failure import OUT,PROFILES


def align_to_initial(initial,alternative,span,initial_assignment):
    # The only inputs to the first association are two sets of predictions and the acoustic clock.
    associations=diarization(initial,alternative,span)['mapping']
    evaluation_map={h:initial_assignment[k] for h,k in associations.items() if k in initial_assignment}
    return associations,evaluation_map


def main():
    sc=Path('results/metrics/espnet_libricss_sc_test')
    paths=[sc/'predictions.jsonl',sc/'evaluation/metrics.jsonl']+[
        Path('results/metrics/beyond_der_local')/p/'libricss/predictions.jsonl'
        for p in ('baseline','hybrid_alpha1','hybrid_alpha2')]
    predictions=[{r['session']:r for r in read_jsonl(p)} for p in paths]
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss' and s['split']=='test'}
    if any(set(p)!=set(sessions) for p in predictions) or len(sessions)!=54:
        raise ValueError('Expected identical 54-recording coverage')
    data=pd.DataFrame(read_jsonl(OUT/'utterances.jsonl')).set_index('utterance_id')
    if not data.index.is_unique:
        raise ValueError('Reference IDs must be unique')
    records=[]
    for name,s in sessions.items():
        base,score,*ta=[x[name] for x in predictions]
        for key,p in zip(PROFILES[3:],ta):
            full=[[0.,p['audio_seconds']]]
            pairs,mapping=align_to_initial(base['segments'],p['segments'],full,score['mapping'])
            hyp=by_speaker(p['segments'],score['scored_uem'])
            by_ref={v:hyp.get(h,[]) for h,v in mapping.items()}
            records.append(dict(session=name,profile=key,seconds=p['audio_seconds'],TA_to_SC=pairs,
                                initial_mapping_for_scoring=score['mapping'],final_scoring_map=mapping))
            for u in s['utterances']:
                iv=intersect([[u['start'],u['end']]],score['scored_uem'])
                data.loc[u['utterance_id'],key+'_aligned']=duration(intersect(iv,by_ref.get(u['speaker'],[])))/duration(iv)
    from evaluation.io import write_jsonl
    write_jsonl(OUT/'estimated_alignment.jsonl',records)
    for key in PROFILES[1:3]:
        data[key+'_aligned']=data[key+'_mapped_activity_recall']
    profiles=PROFILES[1:]
    missed=data.SC_utterance_level_miss
    good=data.SC_mapped_activity_recall>=.5
    matrix=data[['session','leakage_group','ground_truth_speaker','raw_asr_word_errors','SC_mapped_activity_recall']].copy()
    details={}
    for key in profiles:
        cov=data[key+'_aligned']
        if cov.isna().any() or not cov.between(-1e-8,1+1e-8).all():
            raise ValueError('Missing or invalid aligned coverage')
        matrix[key]=cov
        recovered=missed & (cov>=.5)
        damage=good & (cov<.5)
        details[key]=dict(recovered=int(recovered.sum()),initially_good_lost=int(damage.sum()),
                          recovered_with_exact_raw_asr=int((recovered&(data.raw_asr_word_errors==0)).sum()))
    matrix.to_csv('results/recovery_oracle/libricss_estimated_alignment.csv')
    success=matrix.loc[missed,profiles]>=.5
    hit=success.any(axis=1)
    parents=matrix.loc[missed,'leakage_group']
    groups=sorted(matrix.leakage_group.unique())
    values=np.array([[int(hit[parents==g].sum()),*success[parents==g].sum(),int((parents==g).sum())] for g in groups])
    draws=values[np.random.default_rng(2026).integers(0,len(groups),(2000,len(groups)))].sum(1)
    gap=(draws[:,0]-draws[:,1:-1].max(axis=1))/draws[:,-1]
    summary=dict(n=len(matrix),missed=int(missed.sum()),initially_good=int(good.sum()),profiles=details,
                 unique={k:int((success[k]&(success.sum(axis=1)==1)).sum()) for k in profiles},
                 union=int(hit.sum()),best_fixed=int(success.sum().max()),gap=int(hit.sum()-success.sum().max()),
                 gap_fraction_ci95=np.quantile(gap,[.025,.975]).tolist(),clusters=len(groups),
                 inputs={str(p):digest(p) for p in paths+[OUT/'utterances.jsonl']},code_sha256=digest(__file__),
                 scope='Positive-overlap one-to-one alignment to the existing estimated identity set over full audio; unchanged initial SC-to-reference mapping for evaluation. A previously unassigned speaker needs an explicit identity insertion action. Lexical outcomes are measured on the raw channel only.')
    (OUT/'estimated_alignment_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='inputs'},indent=2))


if __name__=='__main__':
    main()
