"""Join acoustic activity outcomes and independently measured oracle-boundary ASR by reference ID."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.figures import plt,save

PROFILES=['SC','SC_spatial','NSD_spatial','TA_baseline','TA_alpha1','TA_alpha2']
SOURCE=[Path('results/failure_analysis')/p for p in ('sc_initializer_utterances.jsonl',
        'estimated_spatial_full_utterances.jsonl','nsd_initialized_spatial_utterances.jsonl')]
SOURCE += [Path('results/metrics/beyond_der_local')/p/'libricss/utterances.jsonl' for p in
           ('baseline','hybrid_alpha1','hybrid_alpha2')]
ASR=Path('results/metrics/libricss_original_asr_test/predictions.jsonl')
OUT=Path('results/metrics/libricss_joint_failure')


def index_by_id(rows,key):
    result={}
    for row in rows:
        uid=row[key]
        if uid in result:
            raise ValueError(f'Duplicate key {uid}')
        result[uid]=row
    return result


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    corpus=index_by_id(read_jsonl(ASR),'manifest_utterance_id')
    manifest=Path('results/manifests/sessions.jsonl')
    sessions=[s for s in read_jsonl(manifest) if s['dataset']=='libricss']
    dev_sources={u['source_utterance_id'] for s in sessions if s['split']=='dev' for u in s['utterances']}
    gt={u['utterance_id']:u for s in sessions if s['split']=='test' for u in s['utterances']}
    if len(corpus)!=4479 or set(corpus)!=set(gt):
        raise ValueError('Original raw ASR does not cover every test utterance')
    aligned=[]
    for path in SOURCE:
        rows=index_by_id((r for r in read_jsonl(path) if r['split']=='test'),'utterance_id')
        if rows.keys()!=corpus.keys():
            raise ValueError(f'Incomplete joint coverage: {path}')
        aligned.append(rows)
    records=[]
    for uid,h in sorted(corpus.items()):
        ref=gt[uid]
        if ref['text'].split()!=h['reference'] or len(h['reference'])!=h['reference_words']:
            raise ValueError(f'ASR transcript mismatch {uid}')
        baseline=aligned[0][uid]
        item={k:baseline[k] for k in ['utterance_id','session','leakage_group','ground_truth_speaker','start','end',
                'duration','total_speaker_count','speaker_total_speaking_duration','concurrent_speaker_count','overlap_ratio','first_appearance','reappearance_gap']}
        item.update(raw_asr_word_errors=h['word_errors'],reference_words=h['reference_words'],
                    reference=h['reference'],raw_asr=h['hypothesis'],source_utterance_id=ref['source_utterance_id'],
                    seen_in_dev=ref['source_utterance_id'] in dev_sources)
        for profile,table in zip(PROFILES,aligned):
            r=table[uid]
            if (r['ground_truth_speaker']!=ref['speaker'] or r['session']!=h['session']
                    or r['start']!=ref['start'] or r['end']!=ref['end']):
                raise ValueError(f'Mismatched reference for {profile}/{uid}')
            for key in ('mapped_activity_recall','utterance_level_miss','speaker_level_miss','speaker_confusion',
                        'overlap_induced_miss'):
                item[f'{profile}_{key}']=r[key]
        records.append(item)
    write_jsonl(OUT/'utterances.jsonl',records)
    df=pd.DataFrame(records)
    # The original recovery protocol uses <5% initial recall and >=50% subsequent coverage.
    misses=df[df.SC_utterance_level_miss].copy()
    actions=PROFILES[1:]
    success=pd.DataFrame({k:misses[k+'_mapped_activity_recall']>=.5 for k in actions},index=misses.index)
    matrix=misses[['utterance_id','session','ground_truth_speaker','overlap_ratio','raw_asr_word_errors']].join(success)
    matrix.to_csv('results/recovery_oracle/libricss_joint_activity_matrix.csv',index=False)
    summary=[]
    for profile in PROFILES:
        for group,sub in [('all',df),('source_unseen_in_dev',df[~df.seen_in_dev]),
                          ('source_seen_in_dev',df[df.seen_in_dev])]:
            for missed,rows in sub.groupby(profile+'_utterance_level_miss'):
                summary.append(dict(profile=profile,cohort=group,activity_miss=bool(missed),n=len(rows),
                    raw_exact=int((rows.raw_asr_word_errors==0).sum()),raw_wrong=int((rows.raw_asr_word_errors>0).sum()),
                    word_errors=int(rows.raw_asr_word_errors.sum()),reference_words=int(rows.reference_words.sum()),
                    raw_WER=rows.raw_asr_word_errors.sum()/rows.reference_words.sum()))
    pd.DataFrame(summary).to_csv('results/tables/libricss_joint_error_attribution.csv',index=False)
    union=success.any(axis=1)
    counts=success.sum()
    best=str(counts.idxmax())
    parent=df.loc[misses.index,'leakage_group']
    series=sorted(df.leakage_group.unique())
    # Resample the nine complete parent groups. Re-optimize best fixed on each bootstrap sample.
    trials=np.random.default_rng(2026).integers(0,len(series),(2000,len(series)))
    totals=np.array([[int(union[parent==p].sum()),*success[parent==p].sum().astype(int),int((parent==p).sum())] for p in series])
    draws=totals[trials].sum(1)
    delta=(draws[:,0]-draws[:,1:-1].max(1))/draws[:,-1]
    gain_ci=np.quantile(delta,[.025,.975]).tolist()
    metrics=dict(corpus=len(df),SC_misses=len(misses),initial_misses_with_exact_raw_ASR=int((misses.raw_asr_word_errors==0).sum()),
        actions=counts.to_dict(),unique={k:int((success[k]&(success.sum(axis=1)==1)).sum()) for k in actions},
        union=int(union.sum()),best_fixed=best,best_fixed_count=int(counts.max()),oracle_gap=int(union.sum()-counts.max()),
        oracle_minus_best_fraction_95ci=gain_ci,source_reuse_occurrences=int(df.seen_in_dev.sum()),
        source_files={str(p):digest(p) for p in [manifest,ASR,*SOURCE]},analysis_sha256=digest(__file__),
        interpretation='Local TA outputs use their own session-global GT-based identity mapping. Predecessor outputs retain the initial mapping. Union measures attainable matched activity only; raw oracle-boundary ASR is scored independently on channel 0 and never redecoded after an action.')
    (OUT/'summary.json').write_text(json.dumps(metrics,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(7.05,2.45),layout='constrained')
    ax.pcolormesh(np.arange(len(misses)+1)+.5,np.arange(len(actions)+1)-.5,success.T.to_numpy(),
                  cmap=plt.matplotlib.colors.ListedColormap(['#e7ebee','#006b85']),vmin=0,vmax=1,rasterized=False)
    ax.set_ylim(len(actions)-.5,-.5)
    ax.set_yticks(np.arange(len(actions)),['SC + spatial','NSD + spatial','TA baseline','TA hybrid α=1','TA hybrid α=2'])
    ax.set_xlabel('Initially missed utterances (stable reference ID order)')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#006b85',label='Coverage ≥ 50%'),Patch(color='#e7ebee',label='Coverage < 50%')],
              loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
    save(fig,'libricss_joint_activity_heatmap','Held-out LibriCSS reference utterances with less than 5% initial matched speaker activity. A colored cell indicates at least 50% matched coverage from the indicated output. Rows include two spatial component paths and three locally trained EEND-TA objectives. Each TA system uses session-wide reference matching. This diagnostic measures speaker-activity coverage. The separately decoded raw-channel transcripts are supplied in the source data.',matrix)
    print(json.dumps({k:v for k,v in metrics.items() if k!='source_files'},indent=2))


if __name__=='__main__':
    main()
