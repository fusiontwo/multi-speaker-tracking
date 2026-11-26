"""Score both saved raw LOCATA Task 3 runs at the center of the eight microphones."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
scorer = base / 'recipes/phasecoder_locata_diagnostic.py'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def scores(rows):
    active = sum(row['evaluated_centers'] for row in rows)
    detected = sum(row['detected'] for row in rows)
    return dict(recordings=len(rows), speech_centers=active, detected=detected,
                external_vad_MAE_deg=sum(row['external_vad_error_sum'] for row in rows) / active,
                detected_MAE_deg=sum(row['sum_angular_error'] for row in rows) / detected,
                external_vad_Acc10_percent=100 * sum(row['external_vad_correct'] for row in rows) / active)


def check(pilot):
    dirs = [root/'outputs'/name for name in ('phase-locata-moving','phase-locata-moving-independent')]
    evaluations = [root/'env'/env/'bin/python' for env in ('community','community-independent')]
    reference = [read(d/'all-frames-diagnostic.json') for d in dirs]
    assert reference[0]['per_recording'] == reference[1]['per_recording']
    roster = [row['source'] for row in reference[0]['per_recording']]
    assert len(set(roster)) == 8 and '/eval/task3/recording4/' in '/' + roster[0]
    records = []
    for name in roster[:1] if pilot else roster:
        split, _, uid, _, _ = Path(name).parts
        key = split + '-' + uid
        with tempfile.TemporaryDirectory(prefix='phasecoder-centroid-') as tmp:
            scratch = Path(tmp)
            restore = [root/'env/data/bin/python', base/'tools/prepare_phase_trajectory.py',
                       '--recording', split+'/'+uid, '--destination', scratch, '--required-time', '--locked-members']
            subprocess.run(restore, check=True)
            assets = read(scratch/(key+'.json'))
            assert len(assets) == 6 and all(sha(scratch/r['file']) == r['sha256'] for r in assets)
            traces = []
            posteriors = []
            for directory, python in zip(dirs,evaluations,strict=True):
                folder = directory/key
                raw, = read(folder/'recordings.json')
                assert {r['file']:r['sha256'] for r in raw['assets']} == {r['file']:r['sha256'] for r in assets}
                posterior = folder/raw['output']
                assert raw['source'] == name and sha(posterior) == raw['sha256']
                posteriors.append(posterior)
                command = [python,scorer,folder,'--task3-recording','--data',scratch,'--appendix-grid',
                           '--microphone-centroid','--recorded-clock']
                subprocess.run(command,check=True)
                before, after = [folder/(label+'-diagnostic.json') for label in ('single-active','single-active-centroid-clock')]
                old, = read(before)['per_recording']
                new, = read(after)['per_recording']
                assert all(old[k]==new[k] for k in ('source','detected','no_source','evaluated_centers'))
                traces.append(dict(environment=str(python),raw_run=str(directory.name),inference_receipt=sha(folder/'recordings.json'),
                                   posterior_sha256=sha(posterior),before_sha256=sha(before),after_sha256=sha(after),
                                   before=old,after=new))
            assert not posteriors[0].samefile(posteriors[1])
            assert traces[0]['before']==traces[1]['before'] and traces[0]['after']==traces[1]['after']
            records.append(dict(source=name,assets=assets,runs=traces))
    def aggregate(stage):
        rows = [r['runs'][0][stage] for r in records]
        return {key:scores([r for r in rows if key=='pooled' or r['source'].startswith(key+'/')])
                for key in ('pooled','dev','eval') if key=='pooled' or any(r['source'].startswith(key+'/') for r in rows)}
    report = dict(scope='Task 3 diagnostic; author activity mask and averaging remain unknown.',
                  paper='https://arxiv.org/abs/2601.21124v2',published_MAE_deg=9.85,scorer_sha256=sha(scorer),
                  before=aggregate('before'),after=aggregate('after'),recordings=records)
    if not pilot:
        assert abs(report['before']['pooled']['external_vad_MAE_deg']-reference[0]['pooled']['external_vad_MAE_deg']) < 1e-12
    dest = base/'evidence/inputs'/('phase-task3-centroid-pilot.json' if pilot else 'phase-task3-centroid.json')
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['before'],report['after'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    check(parser.parse_args().pilot)
