"""Execute the fixed official ArrayDPS profile on complete LOCATA task 2 recordings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import soundfile as sf

from evaluation.io import digest, write_jsonl

DATA = Path('data_external/locata')
OUT = Path('results/metrics/locata_arraydps')
CONFIG = Path('configs/locata_recovery.json')


def freeze():
    config = json.loads(CONFIG.read_text())
    sessions = []
    for split in ('dev', 'eval'):
        listing = json.loads((DATA / f'{split}_archive_listing.json').read_text())
        names = sorted(row['name'] for row in listing if
                       '/task2/' in row['name'] and row['name'].endswith('/benchmark2/audio_array_benchmark2.wav'))
        if not names:
            raise ValueError(f'Empty official cohort: {split}')
        for name in names:
            path = DATA / name
            header = sf.info(path)
            refs = sorted(path.parent.glob('position_source_*.txt'))
            expected_refs = {DATA / row['name'] for row in listing
                             if Path(row['name']).parent == Path(name).parent
                             and Path(row['name']).name.startswith('position_source_')}
            if set(refs) != expected_refs or not 2 <= len(refs) <= len(config['channels']):
                raise ValueError(f'Unexpected source inventory: {path}')
            if header.samplerate != 48000 or header.channels != 12:
                raise ValueError(f'Unexpected array: {path}')
            sessions.append(dict(dataset='locata', session=f'{split}_{path.parent.parent.name}',
                                 split=split, oracle_count=len(refs), duration=header.frames/header.samplerate,
                                 recordings=[dict(recording='benchmark2', audio_paths=[str(path)],
                                                  channels=12, sample_rate=48000)],
                                 audio_sha256=digest(path)))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT/'sessions.jsonl'
    text = ''.join(json.dumps(row)+'\n' for row in sessions)
    if manifest.exists() and manifest.read_text() != text:
        raise ValueError('Frozen input inventory changed')
    if not manifest.exists():
        manifest.write_text(text)
    lock = dict(config=config, config_sha256=digest(CONFIG), manifest_sha256=digest(manifest),
                runner_sha256=digest('baselines/arraydps/run.py'), checkpoint_sha256=digest('checkpoints/arraydps/model_ckpt.pt'))
    protocol = OUT/'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text()) != lock:
        raise ValueError('Frozen separation inputs or configuration changed')
    if not protocol.exists():
        protocol.write_text(json.dumps(lock,indent=2)+'\n')
    return sessions, config, lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    sessions, config, lock = freeze()
    if args.freeze_only:
        return
    for session in sessions:
        key = session['session']
        folder = OUT/key
        folder.mkdir(exist_ok=True)
        cmd = [sys.executable,'-m','baselines.arraydps.run','--manifest',str(OUT/'sessions.jsonl'),
               '--dataset','locata','--session',key,'--recording','benchmark2','--start','0',
               '--duration',str(session['duration']),'--channels',*map(str,config['channels']),
               '--speakers',str(session['oracle_count']),'--speaker-count-source','oracle',
               '--trials',str(config['trials']),'--steps',str(config['steps']),'--seed',str(config['seed']),
               '--recipe',config['arraydps_recipe'],'--output',str(folder)]
        run = folder/'run.json'
        if not run.exists():
            start = time.perf_counter()
            with (folder/'execution.log').open('a') as log:
                subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
            (folder/'command.json').write_text(json.dumps(dict(command=cmd,wall_seconds=time.perf_counter()-start),indent=2))
        r = json.loads(run.read_text())
        expected = dict(session=key,steps=config['steps'],trials=config['trials'],channels=config['channels'],
                        num_sources=session['oracle_count'],duration=session['duration'],recipe=config['arraydps_recipe'],
                        checkpoint_sha256=lock['checkpoint_sha256'])
        if any(r[k] != v for k,v in expected.items()) or r['measurements'][0]['seed'] != config['seed']:
            raise ValueError(f'Run does not match frozen protocol: {key}')
        print(key, r['measurements'][0]['sampling_and_postfilter_seconds'], flush=True)
    write_jsonl(OUT/'completed_runs.jsonl',[dict(session=s['session'],run_sha256=digest(OUT/s['session']/'run.json'))
                                            for s in sessions])


if __name__ == '__main__':
    main()
