"""Estimate the two-pass DiCoW mixture workload from measured native decoder groups."""
import argparse
import gzip
import hashlib
import json
from statistics import mean, median

from dicow_runs import aligned_path, base, conditions, reference_path, root
from native_speaker_batches import cut_speakers


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--completed-prefix', type=int, default=448)
parser.add_argument('--shared-from', type=int, default=384)
args = parser.parse_args()
assert 0 < args.shared_from < args.completed_prefix and args.completed_prefix % 32 == args.shared_from % 32 == 0
jobs = {}
for _, key, size, _, _, stem in conditions:
    if key in ('ami-sdm', 'ami-ihm', 'nsf'):
        continue
    inputs = {}
    for label, path in [('oracle', reference_path(stem)), ('diarizen', aligned_path(key))]:
        with gzip.open(path, 'rt') as stream:
            counts = [len(cut_speakers(json.loads(line))) for line in stream]
        assert len(counts) == size
        inputs[label] = dict(speakers=sum(counts), cutset_sha256=sha(path))
    jobs[key] = dict(mixtures=size, inputs=inputs)

folder = root / 'outputs/dicow-lsmix-1-oracle-ctc-native'
measurements = []
for start in range(0, args.completed_prefix, 32):
    receipt, = (folder / f'group-{start:05d}').glob('attempt-*/completed.json')
    attempt = receipt.parent
    score = json.loads(receipt.read_bytes())
    assert sha(attempt / score['report']) == score['sha256']
    with gzip.open(attempt / 'reference.jsonl.gz', 'rt') as stream:
        assert [len(cut_speakers(json.loads(line))) for line in stream] == [1] * 32
    if (attempt / 'reused-group.json').exists():
        continue
    command = attempt / 'command.json'
    duration = (receipt.stat().st_mtime_ns - command.stat().st_mtime_ns) / 1e9
    assert duration > 0
    measurements.append(dict(start=start, seconds=duration, command_sha256=sha(command),
                             score_sha256=score['sha256'], log_sha256=sha(attempt/'decode.log')))
requests = sum(i['speakers'] for v in jobs.values() for i in v['inputs'].values())
remaining = 2*requests - args.completed_prefix
rates = dict(earlier_groups_median=median(r['seconds'] for r in measurements if r['start'] < args.shared_from),
             shared_groups_mean=mean(r['seconds'] for r in measurements if r['start'] >= args.shared_from))
report = dict(datasets=jobs, unique_mixtures=sum(d['mixtures'] for d in jobs.values()), first_pass_speaker_requests=requests,
              measured_single_speaker_prefix=args.completed_prefix, shared_from=args.shared_from, groups=measurements,
              seconds_per_32_speaker_requests=rates, projected_remaining_speaker_requests=remaining,
              projected_days={k:remaining*v/(32*86400) for k,v in rates.items()},
              assumptions=['Uses the first pass speaker counts again for independent diarization.',
                           'Wall time from the on-device attempt command to the verified score includes loading and scoring.',
                           'One-speaker decoding time per request is extrapolated to other durations, speaker counts and batch shapes.',
                           'GPU queue waits, meeting datasets and the other models are outside this estimate.'])
dest = base / 'evidence/inputs/dicow-mixture-runtime-estimate.json'
dest.write_text(json.dumps(report, indent=2) + '\n')
print(report['unique_mixtures'], requests, remaining, report['projected_days'])
