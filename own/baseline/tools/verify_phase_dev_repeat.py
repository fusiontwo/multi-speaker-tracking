"""Compare two independent PhaseCoder RSL2019 development decodes directly from their per-recording databases."""
import argparse
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()


def read(path):
    return json.loads(path.read_bytes())


def verified_commands(directories, pilot):
    commit = read(base/'locks/sources.json')['phasecoder']['commit']
    weights = {name: info['sha256'] for name, info in read(base/'locks/git-weights.json')['phasecoder'].items()}
    for name, digest in weights.items():
        assert hashlib.sha256((root/'src/phasecoder'/name).read_bytes()).hexdigest() == digest
    commands = []
    for directory, suffix in zip(directories, ('', '-independent'), strict=True):
        path = directory/'command.json'
        if pilot and not suffix and not path.exists():
            commands.append(None)  # The original pilot predates command capture.
            continue
        run = read(path)
        assert run['python'] == str(root/'env'/('phasecoder'+suffix)/'bin/python')
        assert run['source_commit'] == commit and run['checkpoint_files'] == weights
        assert run['corpus'] == 'rsl_dev' and run['pilot'] == pilot and run['fractional_pcm']
        assert run['model_sha256'] == read(directory/'configuration.json')['model']
        commands.append(run)
    if commands[0] is not None:
        assert {k:v for k,v in commands[0].items() if k!='python'} == {k:v for k,v in commands[1].items() if k!='python'}
    return commands


COLUMNS = 'member,raw_sha,frames,azimuth,probability_sha,probabilities,webrtc_center_masks'


def compare_rows(pairs):
    manifest_digest = hashlib.sha256()
    changed = masks_changed = count = frames = 0
    maximum = 0.0
    example = None
    for x,y in pairs:
        assert x is not None and y is not None and x[:4]==y[:4]
        arrays = []
        for row in (x,y):
            raw = zlib.decompress(row[5])
            assert hashlib.sha256(raw).hexdigest()==row[4]
            prob = np.frombuffer(raw,dtype='<f4').reshape(row[2],38)
            assert np.isfinite(prob).all()
            arrays.append(prob)
        delta = float(np.abs(arrays[0]-arrays[1]).max())
        changed += int(np.count_nonzero(arrays[0]!=arrays[1]))
        masks_changed += int(x[6]!=y[6])
        count += 1
        frames += x[2]
        if example is None or delta>maximum:
            maximum=delta
            example=dict(member=x[0],raw_sha256=x[1],frames=x[2],probability_sha256=[x[4],y[4]])
        manifest_digest.update((json.dumps([*x[:5],y[4]],separators=(',',':'))+'\n').encode())
    return dict(inferred=count, frames=frames, probabilities=frames*38, changed_probabilities=changed,
                maximum_absolute_difference=maximum, recordings_with_different_speech_masks=masks_changed,
                example=example, per_recording_hashes_sha256=manifest_digest.hexdigest())


def compare(pilot):
    tag = '-pilot' if pilot else ''
    first = root/'outputs'/('phase-rsl-dev-fractional'+tag)
    second = root/'outputs'/('phase-rsl-dev-fractional-independent'+tag)
    primary_command, config = verified_commands((first, second), pilot)
    geometry = read(first/'array-geometry.json')
    assert geometry == read(second/'array-geometry.json')
    layout = read(first/'layout.json')
    assert layout == read(second/'layout.json') and config['model_sha256'] == layout['model_sha256']
    coverage = read(first/'recordings.json')
    assert coverage == read(second/'recordings.json') and coverage['archive_verified'] == (not pilot)
    configs = [read(f/'configuration.json') for f in (first,second)]
    assert all(c['fractional_pcm'] and c['pilot']==pilot for c in configs)
    assert all(c['model'] == layout['model_sha256'] and c['loader'] == layout['loader_sha256'] for c in configs)
    assert {k:v for k,v in configs[0].items() if k!='recipe_sha256'} == {k:v for k,v in configs[1].items() if k!='recipe_sha256'}
    metrics = [read(f/'webrtc-diagnostic.json') for f in (first,second)]
    databases = [f/'probabilities.sqlite3' for f in (first,second)]
    assert not databases[0].samefile(databases[1])
    for path, score in zip(databases,metrics):
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest() == score['database_sha256']
        assert score['source_speech_members'] == coverage['source_speech_members']
    assert metrics[0]['angle_bins_degrees'] == metrics[1]['angle_bins_degrees'] == list(range(-180,181,10))
    query = f'SELECT {COLUMNS} FROM recordings ORDER BY member'
    with sqlite3.connect(databases[0].as_uri()+'?mode=ro', uri=True) as a, sqlite3.connect(databases[1].as_uri()+'?mode=ro', uri=True) as b:
        stats = compare_rows(zip_longest(a.execute(query), b.execute(query)))
    count, frames, changed = stats['inferred'],stats['frames'],stats['changed_probabilities']
    assert count==coverage['recordings'] and frames==coverage['frames'] and frames>0
    assert coverage['source_speech_members']==count+len(coverage['missing_four_channel_inputs'])
    report=dict(pilot=pilot, members=coverage['source_speech_members'], **stats, independent=config, primary_command=primary_command,
                missing_four_channel_inputs=coverage['missing_four_channel_inputs'],
                primary=metrics[0],repeat=metrics[1],protocol='Author speech masks and exact development roster unverified.')
    target=base/'evidence/inputs'/('phase-rsl-dev-independent'+tag+'.json')
    pending=target.with_suffix('.pending')
    pending.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    pending.replace(target)
    print(f'{count} raw recordings, {frames*38} probabilities, {changed} different.')


def compare_progress():
    directories = [root/'outputs'/('phase-rsl-dev-fractional'+suffix) for suffix in ('','-independent')]
    commands = verified_commands(directories, False)
    assert read(directories[0]/'array-geometry.json') == read(directories[1]/'array-geometry.json')
    configs = [read(d/'configuration.json') for d in directories]
    assert {k:v for k,v in configs[0].items() if k!='recipe_sha256'} == {k:v for k,v in configs[1].items() if k!='recipe_sha256'}
    datasets = [d/'probabilities.sqlite3' for d in directories]
    assert not datasets[0].samefile(datasets[1])
    with sqlite3.connect(datasets[0].as_uri()+'?mode=ro',uri=True) as db:
        db.execute('ATTACH DATABASE ? AS repeat', (datasets[1].as_uri()+'?mode=ro',))
        db.execute('BEGIN')
        counts = [db.execute('SELECT COUNT(*) FROM '+schema+'.recordings').fetchone()[0] for schema in ('main','repeat')]
        query = f'SELECT {COLUMNS} FROM {{0}}.recordings WHERE member IN (SELECT member FROM {{1}}.recordings) ORDER BY member'
        stats = compare_rows(zip_longest(db.execute(query.format('main','repeat')), db.execute(query.format('repeat','main'))))
    assert 0 < stats['inferred'] <= min(counts)
    report = dict(scope='Shared original archive members processed independently so far, with current partial coverage.',
                  recording_counts=counts, source_commit=commands[0]['source_commit'], python=[v['python'] for v in commands],
                  checkpoint_files=commands[0]['checkpoint_files'], configurations=configs, **stats)
    dest=base/'evidence/inputs'/f"phase-rsl-dev-overlap-{stats['inferred']}.json"
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(counts, stats['inferred'], stats['probabilities'], stats['changed_probabilities'], stats['recordings_with_different_speech_masks'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--pilot',action='store_true')
    actions.add_argument('--progress',action='store_true')
    args=parser.parse_args()
    if args.progress:
        compare_progress()
    else:
        compare(args.pilot)
