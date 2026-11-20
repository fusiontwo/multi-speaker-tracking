"""Paired summaries of supplementary experiments; no model reruns."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from .common import dump
from .metrics import paired_cluster_ci


def read(path):return json.loads(path.read_text())


def run(args):
    root=Path(args.run);out=root/'supplementary_statistics';out.mkdir(parents=True,exist_ok=True)
    means=[];contrasts=[]
    def summarize(experiment,condition,metric,values,reference_status):
        values=[float(v) for v in values if v is not None and np.isfinite(v)]
        means.append(dict(experiment=experiment,condition=condition,metric=metric,n=len(values),
            mean=float(np.mean(values)) if values else None,reference_status=reference_status))
    def paired(experiment,condition,metric,rows,unit,reference_status):
        contrasts.append(dict(experiment=experiment,condition=condition,metric=metric,
            **paired_cluster_ci(rows,'delta','cluster'),cluster_definition=unit,paired_observations=len(rows),reference_status=reference_status))
    status='Unverified headset-ASR candidates; user confirmed no separate human annotations'
    corrected=[read(p) for p in (root/'tse_amplitude_correction').glob('*/result.json')]
    if corrected:
        for method in ['speakerbeam','blind_css_enrollment_selection']:
            present=[r for r in corrected if r['target_present']]
            summarize('A3 amplitude correction',method,'normalized target WER',
                [r['metrics'][method]['normalized_target_wer']['wer'] for r in present],'Complete clean target transcript; official peak-matched ASR input')
            rows=[dict(cluster=r['repeat'],delta=r['metrics'][method]['normalized_target_wer']['wer']-r['metrics'][method]['original_metrics']['target_wer']['wer']) for r in present]
            paired('A3 amplitude correction',method,'Normalized minus original target WER',rows,'Five seeded source combinations','Post-hoc interface correction; extraction output preserved')
        present=[r for r in corrected if r['target_present']]
        rows=[dict(cluster=r['repeat'],delta=r['metrics']['speakerbeam']['normalized_target_wer']['wer']-r['metrics']['blind_css_enrollment_selection']['normalized_target_wer']['wer']) for r in present]
        paired('A3 amplitude correction','SpeakerBeam minus enrollment-selected separation','normalized target WER',rows,'Five seeded source combinations','Same peak-matching rule on both preserved outputs')
    c1=[read(p) for p in (root/'wolf_text/C1_metrics').glob('*/*.json')]
    for context,confidence in sorted({(r['context'],r['confidence']) for r in c1}):
        subset=[r for r in c1 if (r['context'],r['confidence'])==(context,confidence)]
        condition=f'{context}/confidence={confidence}'
        for metric in ['wder_before','wder_after','damage_rate','correction_precision','matching_coverage','seconds']:
            summarize('WOLF C1',condition,metric,[r.get(metric) for r in subset],status)
        rows=[dict(cluster=r['session'],delta=r['wder_after']-r['wder_before']) for r in subset if r['wder_after'] is not None and r['wder_before'] is not None]
        paired('WOLF C1',condition,'WDER after minus before',rows,'WOLF recording; cross-recording person identity unknown',status)
    c3=[r for p in (root/'wolf_audio').glob('*/*.json') if 'metrics' in (r:=read(p)) and 'condition' in r]
    base={r['case']['id']:r for r in c3 if r['condition']=='T1_raw_mono'}
    for condition in sorted({r['condition'] for r in c3}):
        subset=[r for r in c3 if r['condition']==condition]
        for metric in ['wer','lexical_supported_correct','lexical_wrong_speaker','lexical_unsupported_insertions','lexical_missed','overlapped_word_recall']:
            summarize('WOLF C3',condition,metric,[r['metrics'].get(metric) for r in subset],status)
        summarize('WOLF C3',condition,'cpWER',[r['metrics']['cpwer']['error_rate'] for r in subset],status)
        if condition!='T1_raw_mono':
            rows=[dict(cluster=r['case']['id'].rsplit('_',1)[0],delta=r['metrics']['cpwer']['error_rate']-base[r['case']['id']]['metrics']['cpwer']['error_rate']) for r in subset]
            paired('WOLF C3',condition+' minus raw mono','cpWER',rows,'WOLF recording; four windows averaged before resampling',status)
    geometry=[read(p) for p in (root/'geometry_simulation').glob('*/result.json')]
    for room,distance,motion in sorted({(r['case']['room'],r['case']['distance'],r['case']['motion']) for r in geometry}):
        subset=[r for r in geometry if (r['case']['room'],r['case']['distance'],r['case']['motion'])==(room,distance,motion)]
        label=f'room={room}/distance={distance}/motion={motion}'
        for method in ['plane_wave_framewise','plane_wave_causal','spherical_wave_framewise','spherical_wave_causal']:
            for metric in ['mae','recall10','recall20','estimated_range_mae','rtf']:
                summarize('Geometry simulation',label+'/'+method,metric,[r['conditions'][method][metric] for r in subset],'Generated geometry; not a physical distance/room intervention')
        rows=[dict(cluster=r['case']['repeat'],delta=r['conditions']['spherical_wave_framewise']['mae']-r['conditions']['plane_wave_framewise']['mae']) for r in subset]
        paired('Geometry simulation',label,'Spherical minus plane wave MAE degrees',rows,'Clean source identity; ten angles paired per source','Generated geometry')
    physical=[read(p) for p in (root/'physical_speech').glob('*/result.json')]
    for n,k in sorted({(r['case']['N'],r['case']['K']) for r in physical}):
        subset=[r for r in physical if (r['case']['N'],r['case']['K'])==(n,k)]
        for method in ['raw_known','raw_unknown','P_known','P_unknown']:
            for metric in ['der','miss','confusion','false_alarm','overlap_speaker_recall','rtf']:
                summarize('Physical speech',f'N={n}/K={k}/{method}',metric,[r['conditions'][method][metric] for r in subset],
                    'Known-source physical replay; automatic VAD and estimated probe arrival timing')
        for count in ['known','unknown']:
            rows=[dict(cluster=r['case']['repeat'],delta=r['conditions']['P_'+count]['der']-r['conditions']['raw_'+count]['der']) for r in subset]
            paired('Physical speech',f'N={n}/K={k}/'+count,'P minus raw DER',rows,'Seeded source/device pairing; five repeats sharing one physical room','Automatic VAD/arrival reference')
    dump(out/'means.json',means);dump(out/'paired_contrasts.json',contrasts)
    if means:
        with (out/'means.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
    dump(out/'completion.json',dict(status='completed',mean_rows=len(means),paired_contrasts=len(contrasts),
        note='Paired cluster bootstrap, 2000 fixed-seed replicates. Exploratory fixed development selections, no new repetitions chosen from p-values. Unverified WOLF references remain unverified after statistical analysis.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);run(p.parse_args())
