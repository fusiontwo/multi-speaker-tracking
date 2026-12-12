"""Continue a long CPU repeat on CUDA at the next saved recording boundary."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('corpus', choices=('alimeeting', 'aishell4'))
parser.add_argument('--worker', type=int, required=True)
parser.add_argument('--community-host', type=int, required=True)
args = parser.parse_args()
model = 'diarizen-v2'
run = model + '-independent-' + args.corpus
folder = root / 'outputs' / run
manifest = folder / 'recordings.json'
score = folder / 'dscore.txt'
score_command = folder / 'command.json'
argv = json.loads(score_command.read_bytes())
assert argv == [str(root / 'env/diarizen-independent/bin/python'), 'recipes/ami.py', model,
                args.corpus, str(folder), '--diarizen-batch', '4']
resume = [argv[0], '-u', *argv[1:], '--resume']
proc = Path('/proc') / str(args.worker)
host = Path('/proc') / str(args.community_host)


def process_state(path):
    try:
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        return fields[0], fields[19]
    except FileNotFoundError:
        return None, None


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_prefix(records):
    if args.corpus == 'aishell4':
        prep = {row['uri']: row for row in map(json.loads, (folder / 'preprocessing.jsonl').read_text().splitlines())}
        assert len(prep) == 20
    for row in records:
        uid = row['uri']
        assert row['device'] == 'cpu'
        assert sha(folder / (uid + '.rttm')) == row['output_sha256']
        if args.corpus == 'aishell4':
            assert sha(root / 'data/aishell4/test/wav' / (uid + '.flac')) == prep[uid]['source_sha256']
            assert prep[uid]['lossless_sha256'] == row['input_sha256']
            wave = folder / (uid + '.flac')
        else:
            wave = root / 'data/alimeeting/far' / (uid + '.flac')
        assert sha(wave) == row['input_sha256']


def finish_cpu_recording():
    worker_id = process_state(proc)[1]
    assert worker_id
    assert (proc / 'cmdline').read_bytes().split(b'\0')[:-1] in (
        list(map(os.fsencode, resume)), list(map(os.fsencode, resume[:-1])))
    cpu_environment = (proc / 'environ').read_bytes().split(b'\0')
    assert b'CUDA_VISIBLE_DEVICES=' in cpu_environment
    previous = json.loads(manifest.read_bytes())
    print('Awaiting the next committed CPU recording after', len(previous), flush=True)
    while json.loads(manifest.read_bytes()) == previous:
        if process_state(proc)[1] != worker_id:
            raise RuntimeError('The CPU worker exited before the next recording was saved')
        time.sleep(.2)
    if score.is_file() or len(json.loads(manifest.read_bytes())) == 20:
        return
    assert process_state(proc)[1] == worker_id
    os.kill(args.worker, signal.SIGSTOP)
    try:
        for _ in range(200):
            if process_state(proc) == ('T', worker_id):
                break
            time.sleep(.01)
        else:
            raise RuntimeError('Could not pause the verified worker')
        payload = manifest.read_bytes()
        records = json.loads(payload)
        assert len({r['uri'] for r in records}) == len(records) and records[:len(previous)] == previous
        assert len(records) > len(previous)
        check_prefix(records)
        prefix = folder / 'recordings-cpu-prefix.json'
        if prefix.exists():
            assert prefix.read_bytes() == payload
        else:
            prefix.write_bytes(payload)
        proof = dict(run=run, saved_cpu_recordings=len(records), last_completed=records[-1]['uri'],
                     cpu_manifest_sha256=sha(prefix), command_sha256=sha(score_command), resume_command=resume)
        if args.corpus == 'aishell4':
            proof['preprocessing_sha256'] = sha(folder / 'preprocessing.jsonl')
        (base / 'evidence/inputs' / (run + '-handoff.json')).write_text(json.dumps(proof, indent=2) + '\n')
        print('Verified CPU prefix', len(records), records[-1]['uri'], flush=True)
        os.kill(args.worker, signal.SIGTERM)
    finally:
        if process_state(proc)[1] == worker_id:
            os.kill(args.worker, signal.SIGCONT)


host_id = process_state(host)[1]
if host_id:
    assert b'recipes/community_benchmark.py\0aishell4\0' in (host / 'cmdline').read_bytes()
if not score.is_file():
    finish_cpu_recording()
env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(root / 'hub'),
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
log = root / 'logs' / (run + '-gpu-tail.log')
if not score.is_file() and host_id and process_state(host)[1] == host_id:
    with (root / 'dicow-compact-pilot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if process_state(host)[1] == host_id and not score.is_file():
            with log.open('ab') as stream:
                start = stream.tell()
                result = subprocess.run(resume, cwd=base, stdout=stream, stderr=subprocess.STDOUT,
                                        env=dict(env, DIARIZEN_CUDA_MEMORY_FRACTION='.26',
                                                 DIARIZEN_WHILE_PROCESS=str(args.community_host)))
            if result.returncode:
                with log.open('rb') as stream:
                    stream.seek(start)
                    if b'out of memory' not in stream.read().lower():
                        result.check_returncode()
if not score.is_file():
    with (root / 'large-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not score.is_file():
            with log.open('ab') as stream:
                subprocess.run(resume, cwd=base, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
assert '*** OVERALL ***' in score.read_text()
audit = (['tools/verify_diarizen_ami_repeat.py', model, '--corpus', args.corpus] if args.corpus == 'alimeeting'
         else ['tools/compare_diarizen_sox_runs.py', '--model', model])
subprocess.run([root / 'env/data/bin/python', *audit], cwd=base, check=True)
subprocess.run([sys.executable, 'tools/results.py', '--model', 'diarizen'], cwd=base, check=True)
