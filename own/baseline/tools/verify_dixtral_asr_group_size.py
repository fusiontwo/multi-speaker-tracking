"""Compare one larger invocation with two completed pinned-runtime ASR invocations."""
import argparse
from collections import Counter
import csv
import fcntl
import gzip
import json
import os
import subprocess
import time

from dixtral_asr_runs import base, datasets, native_group, root, roster, run_paths, sha
from native_speaker_batches import speaker_pairs


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    if path.exists():
        assert read(path) == value, path
        return
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2) + '\n')
    pending.replace(path)


def counts_by_recording(attempt):
    score, = (attempt/'decode').rglob('all_session_wer.csv')
    with score.open() as stream:
        return {row['session_id']: {m:int(row[m]) for m in ('cp_length', 'cp_errors', 'cp_insertions',
                                                            'cp_deletions', 'cp_substitutions')}
                for row in csv.DictReader(stream)}


def main(prepare):
    key = 'lsmix-1'
    folder, environment = run_paths(key, pinned=True)
    control = root/'outputs/dixtral-pinned-lsmix1-group-size'
    control.mkdir(exist_ok=True)
    protocol = read(base/'evidence/inputs/dixtral-asr-protocol.json')
    revision = protocol['checkpoint_revision']
    spec = protocol['table_3'][datasets[key]]
    full = root/'data/manifests'/spec['manifest']
    assert sha(full) == spec['cutset_sha256']
    cuts = roster(full)[:64]
    pairs = speaker_pairs(cuts)
    assert pairs == speaker_pairs(cuts[:32]) + speaker_pairs(cuts[32:]) and len(pairs) == 32
    baseline = {}
    receipts = {}
    transcript = {}
    for start in (0,32):
        receipt, = (folder/f'group-{start:05d}').glob('attempt-*/completed.json')
        checked = native_group(receipt.parent, cuts[start:start+32], revision, environment)
        assert checked == read(receipt)
        receipts[str(receipt)] = sha(receipt)
        per_record = counts_by_recording(receipt.parent)
        assert not set(baseline).intersection(per_record)
        baseline.update(per_record)
        transcript.update(checked['transcript_sha256'])
    lease = [json.loads(s) for s in (folder/'gpu-lease.jsonl').read_text().splitlines()][:2]
    assert [(r['start'], r['end'], r['groups_on_lease'], r['returncode']) for r in lease] == [(0,32,1,0),(32,64,2,0)]
    assert not lease[0]['released'] and len(baseline) == len(transcript) == 64
    plan = dict(manifest_sha256=sha(full), native_pairs=pairs, baseline_receipts=receipts,
                original_elapsed_seconds=lease[1]['elapsed_seconds'],
                criterion='Identical reference and hypothesis bytes and every per-recording cpWER error count for all 64 inputs.')
    with (control/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write(control/'plan.json', json.loads(json.dumps(plan)))
        if prepare:
            print(control/'plan.json')
            return
        attempts = sorted(control.glob('attempt-*'))
        completed = [a for a in attempts if (a/'elapsed.json').exists()]
        if completed:
            attempt, = completed
        else:
            attempt = control/f'attempt-{len(attempts)+1:03d}'
            attempt.mkdir()
            reference = attempt/'reference.jsonl.gz'
            with gzip.open(reference,'wt') as stream:
                for cut in cuts:
                    stream.write(json.dumps(cut)+'\n')
            env = dict(os.environ, DIXTRAL_PYTHON=str(environment/'bin/python'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            cmd = ['bash', str(base/'recipes/dixtral_asr.sh'), str(reference), str(attempt)]
            write(attempt/'command.json', cmd)
            with (root/'large-gpu.lock').open('a') as gpu, (attempt/'decode.log').open('x') as log:
                queued = time.monotonic()
                fcntl.flock(gpu,fcntl.LOCK_EX)
                started = time.monotonic()
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                elapsed = time.monotonic()-started
            write(attempt/'elapsed.json', dict(wait_seconds=started-queued, elapsed_seconds=elapsed))
        combined = native_group(attempt,cuts,revision,environment)
        counts = counts_by_recording(attempt)
        assert transcript.keys() == baseline.keys() == combined['transcript_sha256'].keys() == counts.keys()
        mismatch = [uid for uid in baseline if counts[uid]!=baseline[uid] or combined['transcript_sha256'][uid]!=transcript[uid]]
        report = dict(plan_sha256=sha(control/'plan.json'), environment=str(environment), combined_run=str(attempt),
                      canonical_csv_sha256=combined['native_csv_sha256'], log_sha256=sha(attempt/'decode.log'),
                      recordings=len(counts), pairs=len(pairs), mismatches=mismatch, equivalent=not mismatch,
                      baseline_seconds=plan['original_elapsed_seconds'], combined_timing=read(attempt/'elapsed.json'),
                      baseline_counts=dict(sum((Counter(v) for v in baseline.values()),Counter())),
                      combined_counts=combined['counts'], compared={uid:dict(counts=[baseline[uid],counts[uid]],
                      ref_hyp_sha256=[transcript[uid],combined['transcript_sha256'][uid]]) for uid in baseline})
        write(base/'evidence/inputs/dixtral-pinned-lsmix1-group-size.json',report)
        print(report['recordings'],report['equivalent'],report['baseline_seconds'],report['combined_timing'])
        if mismatch:
            raise SystemExit('Combined invocation changed at least one output')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    main(parser.parse_args().prepare_only)
