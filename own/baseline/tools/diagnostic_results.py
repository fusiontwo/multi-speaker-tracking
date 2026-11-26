"""Export paper comparisons that depend on an intermediate stage or an unconfirmed scoring rule."""
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def export(evidence):
    rows = []

    def read(name):
        return json.loads((evidence/'inputs'/name).read_text())

    def add(model, dataset, condition, count, metric, units, published, observed, scope, source, scored=None):
        rows.append(dict(model=model,dataset=dataset,condition=condition,recordings=count,
                         scored_items=scored,metric=metric,units=units,published=published,observed=observed,
                         observed_minus_published=None if observed is None else observed-float(published),
                         scope=scope,source='inputs/'+source))

    source = 'dicow-diarization-intermediates.json'
    for r in read(source):
        if 'DER_percent_as_printed' not in r:
            continue
        for metric,unit,target,value in [('DER','percent','DER_paper','DER_percent_as_printed'),
                                         ('mean_speaker_count_error','speakers','MSCE_paper','MSCE_observed')]:
            add('dicow',r['dataset'],'DiariZen mask and released alignment',r['expected_recordings'],metric,unit,
                r[target],r[value],'Diarization stage preceding ASR',source)

    for n in (2,3):
        source = f'arraydps-{n}mix-unprocessed.json'
        r = read(source)
        assert r['mixtures']==3000 and not r['separation_model_executed']
        for metric,published in r['published'].items():
            n_scored=r['references']-len(r.get('incomplete_metrics',{}).get(metric,{}).get('missing',[]))
            add('arraydps',f'Spatialized WSJ0-{n}Mix test','Raw mixture at reference microphone 1',r['mixtures'],
                metric,'dB' if metric.endswith('_dB') else 'score',published,r['observed'][metric],
                'Input baseline preceding separation',source,n_scored)

    source = 'phase-rsl-appendix-directions.json'
    r = read(source)
    assert r['recordings']==80 and r['all_windows']==35064
    for mode in r['modes']:
        condition=f"WebRTC VAD mode {mode['mode']}, conditional direction, 250 ms"
        for metric,unit,target,field in [('MAE','degrees',11.63,'MAE_deg'),('Acc@10','percent',82.31,'accuracy_10_percent')]:
            add('phasecoder','RSL2019 test',condition,r['recordings'],metric,unit,target,mode[field],
                'Author evaluation mask and silence convention unconfirmed',source,mode['active'])
    source = 'phase-locata-task3-full.json'
    r = read(source)
    p = r['pooled']
    assert p['recordings']==8 and len(r['per_recording'])==8
    for mask,field,items in [('External speech mask','external_vad_MAE_deg','speech_centers'),
                             ('Model detected direction','detected_MAE_deg','detected')]:
        for average,observed in [('pooled frames',p[field]),('equal split means',r['equal_split_average'][field])]:
            add('phasecoder','LOCATA Task 3 dev + eval',f'{mask}, {average}',8,'MAE','degrees',r['published_MAE_deg'],
                observed,'Author speech frame set and aggregation unconfirmed',source,p[items])

    source = 'community-ramc-reference-control.json'
    if (evidence/'inputs'/source).is_file():
        r = read(source)
        for condition,field in [('Publisher RTTM','serialized_der'),('Two participant labels','participants_only_der')]:
            add('community','RAMC test',condition+', same serialized prediction and UEM',r['recordings'],'DER','percent',
                r['published_der'],r[field],'Sensitivity to reference labels and RTTM precision',source)
    with NamedTemporaryFile(mode='w',dir=evidence,newline='',encoding='utf-8',delete=False) as stream:
        path=Path(stream.name)
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    path.chmod(0o644)
    path.replace(evidence/'diagnostic-results.csv')
    return len(rows)


if __name__=='__main__':
    print(export(Path(__file__).resolve().parents[1]/'evidence'),'diagnostic metric rows')
