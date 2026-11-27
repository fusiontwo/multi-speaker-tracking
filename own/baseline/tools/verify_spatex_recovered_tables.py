"""Compare reconstructed two-second inputs and native outputs with the author's per-scene exports."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import subprocess
from tempfile import NamedTemporaryFile


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
evidence = base / 'evidence/inputs'
work = root / 'outputs/spatex-recovered-seed'
metrics = ('reference_scale_invariant_signal_noise_ratio_i', 'reference_signal_noise_ratio_i',
           'pesq_nb', 'stoi', 'delta_IPD_mean', 'delta_ITD_gccphat_mean', 'delta_ILD_mean')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(stream):
    records = list(csv.DictReader(stream))
    by_id = {r['sample_id']: r for r in records}
    assert len(records) == len(by_id)
    return by_id


def native_csv(folder, subset):
    return folder / 'per_scene/seg_2s' / subset / 'spatex_variable/per_sample.csv'


def score_row(author, local):
    assert author['sample_key'] == local['sample_key']
    return {m: dict(published=float(author[m]), reproduced=float(local[m]),
                    delta=float(local[m])-float(author[m])) for m in metrics}


def main():
    source = read(evidence/'spatex-scene-channels.json')
    report = dict(author_commit=source['author_commit'], subsets={})
    for subset, provenance in source['subsets'].items():
        blob = subprocess.check_output(['git', '-C', root/'src/spatex', 'show',
                                        source['author_commit']+':'+provenance['author_file']])
        assert hashlib.sha256(blob).hexdigest() == provenance['author_csv_sha256']
        authored = rows(io.StringIO(blob.decode()))
        assert len(authored) == 500
        old_csv = native_csv(root/'outputs/spatex-gpu-regenerated', subset)
        assert sha(old_csv) == provenance['raw_run_csv_sha256']
        with old_csv.open() as stream:
            before = rows(stream)
        pilot_csv = native_csv(work/'cpu-pilot', subset)
        with pilot_csv.open() as stream:
            pilot = rows(stream)
        assert list(pilot) == ['000000']
        result = dict(author_csv_sha256=provenance['author_csv_sha256'], pilot_csv_sha256=sha(pilot_csv),
                      pilot_before=score_row(authored['000000'], before['000000']),
                      pilot_after=score_row(authored['000000'], pilot['000000']))
        report['subsets'][subset] = result
        prefix_file=evidence/'spatex-recovered-signals-16.json'
        if prefix_file.is_file() and subset in read(prefix_file):
            prefix=read(prefix_file)[subset]
            assert prefix['count']==len(prefix['rows'])==16
            for uid,r in prefix['rows'].items():
                assert sha(work/'table-cpu'/subset/'500/waveforms'/(uid+'.npz'))==r['raw_wave_sha256']
            compare={}
            for metric in metrics:
                earlier,now=[],[]
                for uid,r in prefix['rows'].items():
                    score=r['metrics'][metric]
                    assert float(authored[uid][metric])==score['published']
                    earlier.append(float(before[uid][metric])-score['published'])
                    now.append(score['delta'])
                compare[metric]=dict(before_mean_absolute=statistics.mean(map(abs,earlier)),
                                     recovered_mean_absolute=statistics.mean(map(abs,now)),
                                     recovered_mean_signed=statistics.mean(now),maximum_absolute=max(map(abs,now)))
            result['first_16_against_authors']=dict(source_sha256=sha(prefix_file),metrics=compare)
        manifest = work / (subset+'-500-inputs.json')
        if manifest.is_file():
            fingerprints = read(manifest)['sha256']
            assert authored.keys() == fingerprints.keys()
            differences = []
            for uid, author in authored.items():
                metadata = work/'data/seg_2s'/subset/'meta'/(uid+'.json')
                assert sha(metadata) == fingerprints[uid][0]
                physical = read(metadata)
                n = physical['n_valid_mics']
                assert n == len(physical['mic_xyz']) and physical['sample_seed'] == 42+int(uid)
                if n != int(author['n_valid_mics']):
                    differences.append(uid)
            result['microphones'] = dict(scenes=len(authored), previous_differences=provenance['different_microphone_count'],
                                         differences=differences, inputs_sha256=sha(manifest))
        spatial = work/'spatial-cpu'/subset/'2/comparison.json'
        if spatial.is_file():
            checked = read(spatial)
            assert checked['identical_to_native_pilot_rows'] == 2
            result['spatial_pilot'] = dict(native_rows_matched=2,receipt_sha256=sha(spatial),
                                           raw_waveforms=checked['raw_files'],spatial_summary=checked['summary'])
        for device in ('cpu', 'cuda'):
            for run, count in [(device,1),(device,500),('default-batch-'+device,8),('default-batch-'+device,500)]:
                directory = work / ('table-'+run) / subset / str(count)
                if not (directory/'completed.json').is_file():
                    continue
                receipt = read(directory/'completed.json')
                table = directory/receipt['csv']
                assert sha(table) == receipt['csv_sha256'] and sha(directory/'command.json') == receipt['command_sha256']
                with table.open() as stream:
                    actual = rows(stream)
                assert len(actual) == count and actual.keys() == receipt['waveforms'].keys()
                for uid, wave in receipt['waveforms'].items():
                    assert sha(directory/'waveforms'/(uid+'.npz')) == wave['file_sha256']
                paired = {uid: score_row(authored[uid], r) for uid, r in actual.items()}
                cfg=read(directory/'command.json')
                default=run.startswith('default-batch-')
                assert cfg['device']==device and ('--eval_batch_size' not in cfg['command'])==default
                measurements = dict(receipt_sha256=sha(directory/'completed.json'), scenes=count, metrics={},
                                    command_sha256=receipt['command_sha256'],eval_batch_size=8 if default else 2)
                if default and count==500:
                    pilot=read(directory/'reused-pilot.json')
                    assert pilot['completed_sha256']==sha(directory.parent/'8/completed.json')
                    assert pilot['full_command_sha256']==receipt['command_sha256']
                    assert pilot['ids']==[f'{i:06}' for i in range(8)]
                    assert all(receipt['waveforms'][uid]==read(directory.parent/'8/completed.json')['waveforms'][uid]
                               for uid in pilot['ids'])
                    measurements['reused_pilot_sha256']=sha(directory/'reused-pilot.json')
                if device == 'cpu' and count == 1:
                    assert actual == pilot
                    measurements['identical_to_uninstrumented_csv'] = True
                recovery = directory/'recovery-check/comparison.json'
                if recovery.is_file():
                    checked=read(recovery)
                    assert checked['native_receipt_sha256']==sha(directory/'completed.json')
                    assert checked['restored_csv_sha256']==sha(table) and checked['identical_metrics_including_loss']
                    measurements['batch_recovery_audit_sha256']=sha(recovery)
                for m in metrics:
                    observations = [x[m] for x in paired.values()]
                    measurements['metrics'][m] = dict(
                        published=statistics.mean(x['published'] for x in observations),
                        reproduced=statistics.mean(x['reproduced'] for x in observations),
                        delta=statistics.mean(x['delta'] for x in observations),
                        mean_absolute_scene_delta=statistics.mean(abs(x['delta']) for x in observations),
                        maximum_absolute_scene_delta=max(abs(x['delta']) for x in observations))
                aggregate = directory/'metrics'/(subset+'.txt')
                lines = [l.split() for l in aggregate.read_text().splitlines() if l.strip() and not l.startswith('#')]
                header, model = lines
                assert model[0] == 'spatex_variable' and len(header) == len(model)
                values = dict(zip(header[1:],model[1:]))
                measurements['native_metrics_sha256'] = sha(aggregate)
                measurements['native_metrics'] = {m:float(values[m]) for m in metrics}
                calibration = work/('spatial-'+run)/subset/str(count)/'comparison.json'
                if count == 500 and calibration.is_file():
                    checked = read(calibration)
                    assert checked['raw_command_sha256'] == receipt['command_sha256']
                    assert checked['input_manifest_sha256'] == sha(work/(subset+'-500-inputs.json'))
                    assert checked['scenes'] == 500 and checked['identical_to_native_pilot_rows'] == 2
                    assert checked['raw_files'] == {uid:v['file_sha256'] for uid,v in receipt['waveforms'].items()}
                    assert checked['csv_sha256'] == sha(calibration.parent/'spatex_variable'/subset/'per_sample.csv')
                    with (calibration.parent/'spatex_variable'/subset/'summary.csv').open() as stream:
                        summary, = csv.DictReader(stream)
                    assert summary == checked['summary'] and float(summary['doa_offset_deg']) == 0
                    assert int(summary['n_samples']) == 500 and int(summary['n_valid']) > 0
                    measurements['spatial_receipt_sha256'] = sha(calibration)
                    measurements['zero_degree'] = dict(Figure2_reference_SI_SNRi_dB=float(summary[metrics[0]]),
                        DOA_drift_deg=float(summary['mean_doa_drift_deg']),Pres_at_5_percent=100*float(summary['pres_at_5deg']))
                result[f'{run}_{count}'] = measurements
    destination = evidence/'spatex-recovered-table-comparison.json'
    with NamedTemporaryFile(mode='w', dir=evidence, delete=False) as temporary:
        json.dump(report, temporary, indent=2, allow_nan=False)
        temporary.write('\n')
    Path(temporary.name).replace(destination)
    for name, result in report['subsets'].items():
        print(name, result.get('microphones', {}).get('differences'), result['pilot_after'][metrics[0]])


if __name__ == '__main__':
    main()
