"""Audit existing speaker misses against pre-clustering VAD on solo speech.

Post-hoc descriptive attribution, not a new model or a causal experiment. Saved
inference is unchanged; GT only defines the analysis intervals. Restricting the
coverage attribution to solo speech avoids crediting another overlapping voice.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl, write_jsonl, digest
from evaluation.intervals import by_speaker, duration, intersect, merge, subtract
from experiments.figures import plt, save
from experiments.initial_clustering_analysis import condition


def main():
    manifest_path = Path('results/manifests/sessions.jsonl')
    records_path = Path('results/failure_analysis/sc_initializer_utterances.jsonl')
    manifest = {s['session']: s for s in read_jsonl(manifest_path) if s['dataset'] == 'libricss'}
    prior = {}
    for row in read_jsonl(records_path):
        key = (row['session'], row['ground_truth_speaker'])
        if key in prior:
            assert prior[key]['speaker_level_miss'] == row['speaker_level_miss']
        prior[key] = row
    rows, evidence = [], []
    for split, count in [('dev', 6), ('test', 54)]:
        root = Path(f'results/metrics/espnet_libricss_sc_{split}')
        predictions = read_jsonl(root/'predictions.jsonl')
        assert len(predictions) == count
        for index, prediction in enumerate(predictions):
            session = manifest[prediction['session']]
            folder = root/f'{index:03d}'
            metadata = json.loads((folder/'metadata.json').read_text())
            assert metadata['conditioning'] == prediction['conditioning'] == 'estimated'
            assert metadata['input']['session'] == session['session']
            vad_path = folder/'data/segments'
            vad = []
            for line in vad_path.read_text().splitlines():
                _, recording, start, end = line.split()
                assert recording == 'recording'
                vad.append([float(start), float(end)])
            assert len(vad) == metadata['vad_segments']
            vad = intersect(vad, session['uem'])
            output = intersect([[s['start'], s['end']] for s in prediction['segments']], session['uem'])
            speakers = by_speaker(session['utterances'], session['uem'])
            for speaker, target in speakers.items():
                other = merge([iv for key, ivs in speakers.items() if key != speaker for iv in ivs])
                solo = subtract(target, other)
                overlap = intersect(target, other)
                solo_vad = intersect(solo, vad)
                solo_output = intersect(solo, output)
                # Four mutually exclusive states expose loss before/after VAD.
                both = duration(intersect(solo_vad, solo_output))
                vad_only = duration(subtract(solo_vad, output))
                output_only = duration(subtract(solo_output, vad))
                neither = duration(subtract(solo, merge(vad+output)))
                np.testing.assert_allclose(sum([both, vad_only, output_only, neither]), duration(solo), atol=1e-8)
                np.testing.assert_allclose(duration(solo)+duration(overlap), duration(target), atol=1e-8)
                old = prior[(session['session'], speaker)]
                rows.append(dict(dataset='libricss', split=split, session=session['session'],
                    ground_truth_speaker=speaker, leakage_group=session['leakage_group'],
                    speaker_level_miss=bool(old['speaker_level_miss']),
                    predicted_speaker_count=len({x['speaker'] for x in prediction['segments']}),
                    reference_speaker_count=len(speakers),
                    paper_missed_speaker=bool(old['paper_missed_speaker']),
                    existing_mapped_speaker_recall=old['speaker_recall'],
                    speaking_seconds=duration(target), solo_seconds=duration(solo),
                    overlapping_seconds=duration(overlap),
                    solo_vad_seconds=duration(solo_vad), solo_output_any_id_seconds=duration(solo_output),
                    solo_vad_recall=duration(solo_vad)/duration(solo) if duration(solo)>0 else None,
                    solo_output_any_id_recall=duration(solo_output)/duration(solo) if duration(solo)>0 else None,
                    solo_vad_and_output_seconds=both, solo_vad_only_seconds=vad_only,
                    solo_output_only_seconds=output_only, solo_neither_seconds=neither,
                    vad_path=str(vad_path), prediction_path=str(folder/'prediction.json')))
            evidence.append(dict(session=session['session'], vad=str(vad_path), vad_sha256=digest(vad_path),
                prediction=str(folder/'prediction.json'), prediction_sha256=digest(folder/'prediction.json')))
    df = pd.DataFrame(rows)
    missed = df[(df.split=='test') & df.speaker_level_miss]
    assert len(df)==480 and len(missed)==9
    summary = dict(status='completed_posthoc_VAD_coverage_attribution_of_saved_SC_predictions',
        total_speaker_instances=len(df), test_speaker_instances=int((df.split=='test').sum()),
        test_exact_zero_speaker_misses=len(missed), independent_missed_parent_sessions=missed.leakage_group.nunique(),
        missed_speaker_speaking_seconds=float(missed.speaking_seconds.sum()),
        missed_speaker_solo_seconds=float(missed.solo_seconds.sum()),
        missed_speaker_overlapping_seconds=float(missed.overlapping_seconds.sum()),
        missed_speaker_solo_vad_seconds=float(missed.solo_vad_seconds.sum()),
        missed_speaker_solo_output_any_id_seconds=float(missed.solo_output_any_id_seconds.sum()),
        missed_speaker_solo_vad_recall=float(missed.solo_vad_seconds.sum()/missed.solo_seconds.sum()) if missed.solo_seconds.sum()>0 else None,
        missed_speaker_solo_output_any_id_recall=float(missed.solo_output_any_id_seconds.sum()/missed.solo_seconds.sum()) if missed.solo_seconds.sum()>0 else None,
        missed_speakers_with_solo_audio=int((missed.solo_seconds>0).sum()),
        missed_speakers_with_any_VAD_covered_solo=int((missed.solo_vad_seconds>0).sum()),
        missed_speakers_with_any_output_covered_solo=int((missed.solo_output_any_id_seconds>0).sum()),
        missed_speaker_predicted_count_histogram={str(k):int(v) for k,v in missed.predicted_speaker_count.value_counts().items()},
        missed_speaker_reference_count_histogram={str(k):int(v) for k,v in missed.reference_speaker_count.value_counts().items()},
        confidence_interval=None,
        limitations=['Post-hoc analysis of already observed test misses; no tuning or new inference',
            'Conditional on exact-zero session-mapped misses; small selected cohort, no population or causal claim',
            'Activity coverage is not correct words or valid source extraction',
            'Overlapping speech cannot identify which voice triggered VAD, so attribution uses solo intervals only',
            'All nine misses have 7 inferred versus 8 reference identities; one-to-one matching cannot cover all 8. This does not isolate why count selection fails or prove that forcing 8 would recover the correct identities.',
            'Original cited initializer only, not trained MCA-DCF-DS'],
        source_hashes={str(manifest_path):digest(manifest_path),str(records_path):digest(records_path),
            __file__:digest(__file__)}, provenance=evidence)
    out=Path('results/metrics/sc_miss_mechanisms');out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    write_jsonl('results/failure_analysis/sc_speaker_vad_attribution.jsonl', rows)
    df.to_csv('results/tables/sc_speaker_vad_attribution.csv',index=False)
    missed.to_csv('results/tables/sc_missed_speaker_vad_attribution.csv',index=False)
    # All nine observed exact-zero test misses, in stable recording/ID order.
    plot=missed.sort_values(['session','ground_truth_speaker']).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(7.05,3.6))
    y=np.arange(len(plot))
    covered=plot.solo_vad_seconds.to_numpy()
    not_covered=plot.solo_seconds.to_numpy()-covered
    ax.barh(y,covered,height=.65,color='#0072B2',label='VAD-covered solo speech')
    ax.barh(y,not_covered,left=covered,height=.65,color='#AEB6BF',label='Solo speech outside VAD')
    labels=[r.leakage_group.replace('libricss:session','S')+' / '+condition(r.session)+' / '+r.ground_truth_speaker
            for r in plot.itertuples()]
    for i,r in enumerate(plot.itertuples()):
        ax.text(r.solo_seconds+.6,i,f'{100*r.solo_vad_recall:.1f}%',va='center',fontsize=8)
    ax.set(yticks=y,yticklabels=labels,xlabel='Ground-truth solo speaking duration (s)',
           ylabel='Parent / condition / GT speaker',xlim=(0,plot.solo_seconds.max()*1.18))
    ax.invert_yaxis();ax.grid(axis='x',alpha=.16)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.15),ncol=2,frameon=False,fontsize=8)
    fig.tight_layout()
    save(fig,'sc_missed_speaker_vad_attribution',
        'Every exact-zero session-mapped speaker miss from the cited SC initializer on 54 LibriCSS test recordings: nine speaker instances in seven parent sessions. Each bar contains only reference solo speech, excluding overlapping voices that could independently trigger VAD. Blue spans were retained by the estimated pre-clustering VAD and by the final activity output under other session-mapped IDs; gray spans were outside VAD. Percent labels denote solo VAD coverage, not correct identity or words. All nine speakers have some retained solo activity. This post-hoc audit rules out complete VAD non-detection as the sole explanation for these cases, but cannot distinguish embedding, clustering, count estimation, or assignment errors. It is not full MCA-DCF-DS or a causal intervention.',plot)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('provenance','source_hashes')},indent=2))


if __name__=='__main__':
    main()
