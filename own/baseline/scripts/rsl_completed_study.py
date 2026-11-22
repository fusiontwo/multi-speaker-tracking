"""Run PhaseCoder on a verified RSL release, reusing completed native evaluations."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

from evaluation.io import digest


METRICS = Path('results/metrics')
SOURCE = METRICS/'rsl_release_inventory'
TEST = METRICS/'phasecoder_rsl_test'
STAGES = {
    'native': (TEST/'whole_test_directory.json',
               ['.venv-phasecoder/bin/python', '-u', '-m', 'experiments.rsl_recovered_test']),
    'gain': (TEST/'gain_whole/summary.json',
             ['.venv/bin/python', '-u', '-m', 'experiments.rsl_gain_analysis', '--whole']),
    'positions': (METRICS/'phasecoder_rsl/all_positions.json',
                  ['.venv-phasecoder/bin/python', '-u', '-m', 'experiments.phasecoder_rsl', '--require-full']),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stages', nargs='+', choices=tuple(STAGES))
    parser.add_argument('--wait-for-release', action='store_true')
    args = parser.parse_args()
    release = SOURCE/'complete.json'
    while args.wait_for_release and not release.is_file():
        time.sleep(15)
    protocol = json.loads((SOURCE/'protocol.json').read_text())
    receipt = json.loads(release.read_text())
    if (receipt['official_md5'] != protocol['official_MD5'] or receipt['bytes'] != protocol['bytes']
            or receipt['inventory_sha256'] != digest(SOURCE/'members.jsonl')):
        raise ValueError('RSL release provenance changed')
    with (SOURCE/'members.jsonl').open() as src:
        names = [row for row in map(json.loads, src)
                 if 'test_data' in Path(row['path']).parts and row['path'].lower().endswith('.wav')]
    if not names or len({row['path'] for row in names}) != len(names):
        raise ValueError('Invalid original evaluation inventory')
    for stage in args.stages:
        target, command = STAGES[stage]
        with Path('results/logs/rsl_inference.lock').open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            if not target.is_file():
                subprocess.run(command, check=True)
            evidence = json.loads(target.read_text())
            if stage == 'native':
                if (evidence['recordings'] != len(names) or not evidence['source_archive_complete']
                        or evidence['records_sha256'] != digest(TEST/'whole_test_directory_frames.csv.gz')):
                    raise ValueError('Native scores do not cover the verified archive')
                for row in names:
                    folder = TEST/Path(row['path']).stem
                    native = json.loads((folder/'complete.json').read_text())
                    if native['input_sha256'] != row['sha256'] or native['protocol_sha256'] != evidence['protocol_sha256']:
                        raise ValueError(f'Changed evaluation input in {folder}')
                    for head in native['outputs']:
                        if digest(folder/(head['mode']+'.npz')) != head['sha256']:
                            raise ValueError(f'Changed predicted probabilities in {folder}')
            if stage == 'gain' and (evidence['recordings'] != len(names)
                    or evidence['active_frame_csv_sha256'] != digest(target.parent/'paired_frames.csv.gz')):
                raise ValueError('Incomplete RSL gain comparison')
            if stage == 'positions' and (evidence['recordings'] != 144
                    or evidence['frame_csv_sha256'] != digest(target.parent/'all_positions_frames.csv')):
                raise ValueError('Incomplete 144-position diagnostic')
            print(stage, target, digest(target), flush=True)


if __name__ == '__main__':
    main()
