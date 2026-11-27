"""Export paper comparisons that depend on an intermediate stage or an unconfirmed scoring rule."""
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def export(evidence):
    rows = []

    def read(name):
        return json.loads((evidence/'inputs'/name).read_text())

    def add(model, dataset, condition, count, metric, units, published, observed, scope, source, scored=None,
            independent=None, repeat_source=None):
        rows.append(dict(model=model,dataset=dataset,condition=condition,recordings=count,
                         scored_items=scored,metric=metric,units=units,published=published,observed=observed,
                         observed_minus_published=None if observed is None or published is None else observed-float(published),
                         independent_observed=independent,
                         independent_minus_published=None if independent is None or published is None else independent-float(published),
                         scope=scope,source='inputs/'+source,independent_source='inputs/'+repeat_source if repeat_source else None))

    source='spatex-recovered-table-comparison.json'
    if (evidence/'inputs'/source).is_file():
        units=dict(reference_scale_invariant_signal_noise_ratio_i='dB',reference_signal_noise_ratio_i='dB',
                   pesq_nb='PESQ',stoi='ratio',delta_IPD_mean='radians',delta_ITD_gccphat_mean='microseconds',delta_ILD_mean='dB')
        for subset,record in read(source)['subsets'].items():
            for metric,values in record['pilot_after'].items():
                add('spatex','LibriSpeech test-clean',subset+' 2s scene 000000, earlier validation seed',
                    1,metric,units[metric],values['published'],values['reproduced'],'Single raw-input CPU pilot.',source)
            for run in ('cpu','cuda','default-batch-cpu','default-batch-cuda'):
                if run+'_500' in record:
                    table=record[run+'_500']
                    batch=table['eval_batch_size']
                    for metric,values in table['metrics'].items():
                        add('spatex','LibriSpeech test-clean',f'{subset} 2s, earlier validation seed, {run}, batch {batch}',
                            500,metric,units[metric],values['published'],values['reproduced'],
                            'Full reconstructed split paired by scene ID with author CSV. Original WAV hashes unavailable.',source)
    source='spatex-recovered-demo-decodes.json'
    if (evidence/'inputs'/source).is_file():
        for case,record in read(source)['demos'].items():
            signals=record['measurements_on_author_mixture_and_target']
            key='reference_scale_invariant_signal_noise_ratio_i'
            for variant in ('author_input_control','reconstructed'):
                add('spatex','Published six-second demonstration',case+', '+variant,1,'SI-SNRi','dB',
                    signals['published'][key],signals[variant][key],
                    'Reference channel of the published mixture and target.',source)
    for record in sorted((evidence/'inputs').glob('moss-alimeeting-first-*-pair.json')):
        source=record.name
        prefix=read(source)['ordered_prefix']
        n=prefix['count']
        assert source==f'moss-alimeeting-first-{n}-pair.json' and 0<n<20
        for key,label in [('cer_no_spk','CER'),('cp_cer','cpCER')]:
            scores=prefix['scores']
            add('moss','AliMeeting far test',f'First {n} meetings in release order',prefix['count'],
                label,'percent',None,scores['first']['native'][key],
                'Partial corpus, raw inference and scoring in both environments.',source,
                independent=scores['independent']['native'][key],repeat_source=source)
    for record in sorted((evidence/'inputs').glob('moss-aishell-original-first-*-pair.json')):
        source=record.name
        data=read(source)
        n=data['count']
        assert source==f'moss-aishell-original-first-{n}-pair.json' and 0<n<data['total']==20
        for key,label in [('cer_no_spk','CER'),('cp_cer','cpCER')]:
            add('moss','AISHELL-4 test',f'First {n} original eight-channel recordings in release order',
                data['count'],label,'percent',None,data['runs']['first']['native'][key],
                'Partial corpus, raw inference and scoring in both environments.',source,
                independent=data['runs']['independent']['native'][key],repeat_source=source)
    source='lseend-simulation-two-examples.json'
    if (evidence/'inputs'/source).is_file():
        check=read(source)
        assert not check['complete_split'] and len(check['runs'])==2
        add('lseend','Sim4spk released examples','Native simulated-data test_step, 0.25 s collar, median 11',
            len(check['records']),'DER','percent',None,check['der_percent'],
            'Two released raw recordings bearing the test corpus ID. No published score on this pair.',source,
            scored=check['independent_frames'],independent=check['der_percent'],repeat_source=source)
    source='lseend-ami-figure3-prefix-scores.json'
    if (evidence/'inputs'/source).is_file():
        result=read(source)
        for row in result['prefixes']:
            add('lseend','AMI development',f"First {row['seconds']} s of each full raw inference",18,'DER','percent',
                row['smoothed_plot_DER'],row['full_inference_prefix_DER'],'Published Figure 3 values are smoothed.',source)
        row=result['native_prefix']
        add('lseend','AMI development','Fresh 100 s prefix inference',18,'DER','percent',result['prefixes'][0]['smoothed_plot_DER'],
            row['DER'],'Each original meeting is truncated before the official Lightning test step.',source)
    source = 'dicow-ami-ihm-oracle-paired.json'
    if (evidence/'inputs'/source).is_file():
        comparison = read(source)
        assert comparison['runs']==['dicow-ami-ihm-oracle-ctc','dicow-independent-ami-ihm-oracle']
        a,b = comparison['totals']
        assert len(comparison['rows'])==16 and a['length']==b['length']
        add('dicow','AMI IHM-mix','Oracle turns, grouped by meeting before native-order restoration',
            16,'tcpWER','percent',11.0,a['wer_percent'],'Both environments decoded raw audio in meeting groups.',
            source,a['length'],b['wer_percent'],source)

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

    source = 'arraydps-table2-first-draws-pair.json'
    if (evidence/'inputs'/source).is_file():
        first, repeat = read(source)['runs']
        for metric, stats in first['metrics'].items():
            for field, label in [('mean','five-draw mean'),('sample_std','five-draw sample SD'),
                                 ('oracle_max','five-draw oracle maximum'),('maximum_likelihood','reconstruction-SNR selection')]:
                add('arraydps','Spatialized WSJ0-2Mix test','Table 2 first mixture, '+label,1,metric,
                    'dB' if metric.endswith('_dB') else 'score',None,stats[field],
                    'One original mixture, five draws per environment with distinct local seeds',
                    source,5,repeat['metrics'][metric][field],source)

    source = 'phase-rsl-appendix-directions.json'
    r = read(source)
    assert r['recordings']==80 and r['all_windows']==35064
    repeat_name = 'phase-rsl-independent.json'
    repeat = read(repeat_name)['metrics'] if (evidence/'inputs'/repeat_name).is_file() else None
    if repeat:
        assert r['modes']==repeat['primary']
    for mode in r['modes']:
        condition=f"WebRTC VAD mode {mode['mode']}, conditional direction, 250 ms"
        for metric,unit,target,field in [('MAE','degrees',11.63,'MAE_deg'),('Acc@10','percent',82.31,'accuracy_10_percent')]:
            add('phasecoder','RSL2019 test',condition,r['recordings'],metric,unit,target,mode[field],
                'Author evaluation mask and silence convention unconfirmed',source,mode['active'],
                repeat['independent'][mode['mode']][field] if repeat else None, repeat_name if repeat else None)

    source = 'phase-figure4-raster-paired.json'
    if (evidence/'inputs'/source).is_file():
        graph=read(source)
        assert graph['differing_probabilities']==0
        for metric,key,unit in [('MAE_to_published_predictions','mean_difference_from_plotted_model_deg','degrees'),
                                ('matching_published_directions','matching_directions','points')]:
            add('phasecoder','LOCATA eval Task 3 recording 4','Figure 4, 160 ms graph clock, window starts at plotted time',
                1,metric,unit,None,graph[key],'Digitized model outputs from the paper figure.',source,
                scored=graph['plotted'],independent=graph[key],repeat_source=source)
    source = 'phase-rsl-activity-windows.json'
    if (evidence/'inputs'/source).is_file():
        r = read(source)
        assert r['recordings']==80 and r['all_windows']==35064 and len(r['summary'])==4
        for mode in r['summary']:
            for field,metric,unit,target in [('MAE_deg','MAE','degrees',11.63),('Acc10_percent','Acc10','percent',82.31)]:
                add('phasecoder','RSL2019 test',f"250 ms activity coverage, WebRTC mode {mode['mode']}",
                    80,metric,unit,target,mode['coverage'][field],
                    'GI-DOAEnet activity fraction applied to PhaseCoder windows; paper mask unverified',
                    source,mode['coverage']['active'])

    dev_name = 'phase-rsl-dev-appendix-directions.json'
    dev_repeat = 'phase-rsl-dev-independent.json'
    if (evidence/'inputs'/dev_name).is_file():
        dev = read(dev_name)
        paired = read(dev_repeat) if (evidence/'inputs'/dev_repeat).is_file() else None
        assert not dev['pilot'] and dev['source_speech_members']==dev['recordings']+dev['unavailable']
        if paired:
            assert not paired['pilot'] and paired['primary']==dev
        for key, data in [('all available positions',dev),('paper_10_degree_positions',dev['source_angle_groups']['paper_10_degree_positions'])]:
            other = paired['repeat'] if paired else None
            if other and key!='all available positions':
                other=other['source_angle_groups'][key]
            for mode in data['modes']:
                index=mode['mode']
                for metric,unit,target,field in [('MAE','degrees',4.33,'direction_given_speech_MAE_deg'),
                                                 ('Acc@10','percent',95.54,'direction_given_speech_accuracy_percent')]:
                    add('phasecoder','RSL2019 dev',f'{key}, WebRTC VAD mode {index}, conditional direction',
                        data['recordings'],metric,unit,target,mode[field],
                        'Four-channel recordings available in the source archive. Paper speech masks and exact roster unverified.',
                        dev_name,mode['speech_frames'],other['modes'][index][field] if other else None,dev_repeat if other else None)

    source = 'phase-locata-appendix-directions.json'
    r = read(source)
    assert len(r['per_recording'])==31
    repeat_name = 'phase-locata-independent.json'
    repeat = read(repeat_name)['metrics'] if (evidence/'inputs'/repeat_name).is_file() else None
    values = r['equal_split_average']
    if repeat:
        assert values==repeat['primary']['equal_split_average']
    for metric,units,published,field in [('MAE','degrees',7.44,'external_vad_37_class_MAE_deg'),
                                         ('Acc@10','percent',86.96,'external_vad_37_class_Acc10_percent')]:
        add('phasecoder','LOCATA Tasks 1 + 2 dev + eval','External speech mask, one active source, equal split means',
            len(r['per_recording']),metric,units,published,values[field],
            '31 distributed recordings and 30 in the paper. Exact active frames and multi-source treatment unconfirmed.',
            source,sum(split['single_active_valid_centers'] for split in r['per_split'].values()),
            repeat['independent']['equal_split_average'][field] if repeat else None,repeat_name if repeat else None)
    source = 'phase-locata-centroid-control.json'
    if (evidence/'inputs'/source).exists():
        control = read(source)
        first, second = [run['scores']['single-active-centroid-clock'] for run in control['runs']]
        count = sum(v['single_active_valid_centers'] for v in first['splits'].values())
        for metric,unit,target,field in [('MAE','degrees',7.44,'external_vad_37_class_MAE_deg'),
                                        ('Acc@10','percent',86.96,'external_vad_37_class_Acc10_percent')]:
            add('phasecoder','LOCATA Tasks 1 + 2 dev + eval','Tracked centroid of microphones 1–8, exact sample clock',
                len(control['recordings']),metric,unit,target,first['averages'][field],
                'Corrected reference angle. Paper recording roster and speech mask unconfirmed.',
                source,count,second['averages'][field],source)
    source='phase-locata-official-clock-scores.json'
    if (evidence/'inputs'/source).is_file():
        runs=list(read(source)['checked_runs'].values())
        assert len(runs)==2
        for clock, by_roster in runs[0]['scores'].items():
            for roster, primary in by_roster.items():
                second=runs[1]['scores'][clock][roster]
                for metric,unit,target in [('MAE','degrees',7.44),('Acc10','percent',86.96)]:
                    add('phasecoder','LOCATA static tasks',f'Tracked microphones, {clock} VAD, {roster}',
                        31 if roster=='released_31' else 30,metric,unit,target,primary[metric],
                        'Both raw runs, publisher source/array labels; paper roster and mask unverified.',source,
                        scored=primary['evaluated_centers'],independent=second[metric],repeat_source=source)
    for split in ('test','dev'):
        source=f'lseend-ami-upstream-sox-{split}.json'
        if (evidence/'inputs'/source).is_file():
            study=read(source)
            add('lseend','AMI '+split,'Upstream EEND simulation SoX conversion on AMI headset mix',
                study['recordings'],'DER','percent',study['published'],study['DER_percent'][1],
                'Full original audio under the upstream comparator; LS-EEND authors’ 8 kHz conversion unverified.',source)
        source=f'lseend-upstream-oracle-{split}.json'
        if (evidence/'inputs'/source).is_file():
            study=read(source)
            add('lseend','AMI '+split,'Upstream EEND SoX conversion with released oracle SAD',
                study['recordings'],'DER','percent',study['published'],study['DER'][1],study['scope'],source)
    for room in (0,15,999,1015,1120):
        for suffix in ('','-independent'):
            source=f'arraydps-sms-native-scores-{room}{suffix}.json'
            if not (evidence/'inputs'/source).is_file():continue
            study=read(source)
            for key,units in [('SDR_dB','dB'),('SI_SDR_dB','dB'),('PESQ','PESQ'),('eSTOI','ratio')]:
                add('arraydps','SMS-WSJ listening demonstration',f'Room {room}, maximum-likelihood draw, {study["observer"]}',
                    1,key,units,study['author_summary']['maximum_likelihood'][key],study['local_summary']['maximum_likelihood'][key],
                    'Reference column scores the authors’ released demo signals. '+study['local'][0]['source']+'.',source)
    source = 'phase-static-tracked-geometry.json'
    if (evidence/'inputs'/source).exists():
        report = read(source)
        first, second = [run['averages'] for run in report['runs']]
        for metric,unit,target,field in [('MAE','degrees',7.44,'external_vad_37_class_MAE_deg'),
                                       ('Acc@10','percent',86.96,'external_vad_37_class_Acc10_percent')]:
            add('phasecoder','LOCATA Tasks 1 + 2 dev + eval','Tracked microphone geometry in inference and scoring',
                report['recordings'],metric,unit,target,first[field],report['scope'],source,
                report['evaluated_centers'],second[field],source)
        weights=report['utterance_weighting_control']
        for metric,unit,target,field in [('MAE','degrees',7.44,'MAE_deg'),('Acc@10','percent',86.96,'Acc10_percent')]:
            value=weights['equal_split_mean'][field]
            add('phasecoder','LOCATA Tasks 1 + 2 dev + eval','Equal weight per recording within each split',
                report['recordings'],metric,unit,target,value,weights['scope'],source,report['evaluated_centers'],value,source)
    source = 'phase-locata-challenge-vad-control.json'
    if (evidence/'inputs'/source).is_file():
        report = read(source)
        score = report['scores']['organizer_tracker_vad']
        centers = sum(row['single_active_valid_centers'] for row in score['per_split'].values())
        for metric,unit,target,field in [('MAE','degrees',7.44,'external_vad_37_class_MAE_deg'),
                                        ('Acc@10','percent',86.96,'external_vad_37_class_Acc10_percent')]:
            value = score['equal_split_average'][field]
            add('phasecoder','LOCATA Tasks 1 + 2 dev + eval','Organizer activity mask at 120 Hz tracker timestamps',
                report['recorded_files'],metric,unit,target,value,report['scope'],source,centers,value,source)
    source = 'phase-task3-tracked-geometry.json'
    if (evidence/'inputs'/source).exists():
        report=read(source)
        first,second=report['runs']
        add('phasecoder','LOCATA Task 3 dev + eval','Tracked microphone geometry, pooled active frames',
            len(report['recordings']),'MAE','degrees',9.85,first['pooled']['external_vad_MAE_deg'],report['scope'],
            source,first['pooled']['speech_centers'],second['pooled']['external_vad_MAE_deg'],source)
    source = 'phase-locata-task3-full.json'
    r = read(source)
    p = r['pooled']
    assert p['recordings']==8 and len(r['per_recording'])==8
    repeat_name = 'phase-locata-task3-independent.json'
    repeat = read(repeat_name) if (evidence/'inputs'/repeat_name).is_file() else None
    for mask,field,items in [('External speech mask','external_vad_MAE_deg','speech_centers'),
                             ('Model detected direction','detected_MAE_deg','detected')]:
        for average,summary in [('pooled frames','pooled'),('equal split means','equal_split_average')]:
            add('phasecoder','LOCATA Task 3 dev + eval',f'{mask}, {average}',8,'MAE','degrees',r['published_MAE_deg'],
                r[summary][field],'Author speech frame set and aggregation unconfirmed',source,p[items],
                repeat[summary][field] if repeat else None,repeat_name if repeat else None)

    source = 'phase-task3-centroid.json'
    if (evidence/'inputs'/source).is_file():
        corrected = read(source)
        pooled = corrected['after']['pooled']
        assert all(r['runs'][0]['after']==r['runs'][1]['after'] for r in corrected['recordings'])
        for field, count, label in [('external_vad_MAE_deg','speech_centers','External speech mask'),
                                    ('detected_MAE_deg','detected','Model detected direction')]:
            add('phasecoder','LOCATA Task 3 dev + eval',label+', tracked centroid of eight microphones, pooled frames',
                pooled['recordings'],'MAE','degrees',corrected['published_MAE_deg'],pooled[field],
                'Corrected target origin. Author speech mask and averaging unconfirmed.',
                source,pooled[count],pooled[field],source)

    for split in ('dev','test'):
        source = f'lseend-streaming-{split}.json'
        if (evidence/'inputs'/source).is_file():
            r = read(source)
            assert r['full_split'] and r['recordings']=={'dev':18,'test':16}[split]
            add('lseend','AMI '+split,'Official frame-by-frame streaming decoder',r['recordings'],'DER','percent',
                r['paper_DER'],r['DER_percent'],'Alternative release decoder compared with Table VII',source,r['frames'])

    for model,overlap in [('diarizen',2),('diarizen-v2',4)]:
        source = f'{model}-ramc-label-control-full.json'
        repeat_name = f'{model}-independent-ramc-label-control-full.json'
        if not (evidence/'inputs'/source).is_file():
            continue
        r = read(source)
        repeat = read(repeat_name) if (evidence/'inputs'/repeat_name).is_file() else None
        assert not r['pilot'] and r['recordings']==43
        for field,label in [('publisher','Publisher RTTM'),('participants','Two participant labels')]:
            add('diarizen','RAMC test',f'{overlap}-speaker overlap, {label}, unchanged evaluation region',43,
                'DER','percent',11.0,r['scores'][field]['DER_percent'],'Effect of reference speaker IDs',source,
                independent=repeat['scores'][field]['DER_percent'] if repeat else None,repeat_source=repeat_name if repeat else None)

    source = 'community-ramc-reference-control.json'
    if (evidence/'inputs'/source).is_file():
        r = read(source)
        for condition,field in [('Publisher RTTM','serialized_der'),('Two participant labels','participants_only_der')]:
            add('community','RAMC test',condition+', same serialized prediction and UEM',r['recordings'],'DER','percent',
                r['published_der'],r[field],'Sensitivity to reference labels and RTTM precision',source)
    for corpus, dataset, count, published in [('msdwild','MSDWild few.val',490,22.8),
                                               ('alimeeting','AliMeeting test channel 1',20,20.3)]:
        source = f'community-{corpus}-rttm-labels.json'
        if not (evidence/'inputs'/source).is_file():
            continue
        r = read(source)
        assert r['recordings'] == count
        for field, condition in [('native','Distinct native IDs, unrounded times'),
                                 ('collapsed_labels_full_precision', 'Text speaker IDs, unrounded times'),
                                 ('serialized', 'Official RTTM'),
                                 ('distinct_labels_serialized', 'RTTM preserving each distinct speaker')]:
            add('community', dataset, condition, count, 'DER', 'percent', published,
                r['DER_percent'][field], 'Export diagnostic on the native raw-audio run', source)
    source = 'dixtral-summary-device-pairs-64.json'
    if (evidence/'inputs'/source).is_file():
        r = read(source)
        add('dixtral','NSF-QA eval','First 64 original CPU prompts, independently generated on CUDA',
            r['paired_recordings'],'ROUGE-L','points',None,r['first_paired_ROUGE_L'],
            'Paired original audio subsets with the same speaker, question and five references',source,
            scored=r['paired_prompts'],independent=r['repeat_paired_ROUGE_L'],repeat_source=source)
    source = 'dixtral-cpu-native-batch-comparison.json'
    if (evidence/'inputs'/source).is_file():
        r = read(source)
        summaries = [row for row in r['rows'] if row['qa_type']=='summary']
        assert len(r['raw_recordings'])==1 and len(summaries)==3
        assert len({(row['cut'],row['speaker'],tuple(row['best_ROUGE_L'])) for row in summaries})==1
        for batch,score in zip(r['batch_sizes'],summaries[0]['best_ROUGE_L'],strict=True):
            add('dixtral','NSF-QA eval',f'Linda, source rows 1428–1431, official CPU batch size {batch}',
                1,'ROUGE-L','points',None,score,'One distinct speaker summary compared with five references',
                source,scored=1)
    source = 'dihard-catalog-run-scores.json'
    if (evidence/'inputs'/source).is_file():
        pilot = read(source)
        assert pilot['available_recordings']==1 and pilot['test_roster']==259
        ds = 'DIHARD III, LDC public sample '+pilot['recording']
        scope = 'One catalog recording; corpus score and official UEM unavailable'
        for name, values in pilot['measurements'].items():
            if name == 'lseend':
                first, repeat = values
                for metric, condition in [('DER_percent','Automatic SAD'),('oracle_SAD_DER_percent','Oracle SAD')]:
                    add(name,ds,condition,1,'DER','percent',None,first[metric],scope,source,
                        independent=repeat[metric],repeat_source=source)
            elif name.startswith('nemotron-'):
                add('nemotron',ds,name.split('-')[1]+' s, CPU default precision',1,'DER','percent',None,
                    values['DER_percent'],scope,source)
            else:
                add('diarizen' if name=='diarizen-v2' else name,ds,name,1,'DER','percent',None,
                    values['DER_percent'],scope,source)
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
