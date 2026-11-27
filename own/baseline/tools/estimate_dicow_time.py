"""Estimate the two-pass DiCoW mixture workload from measured native decoder groups."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from collections import defaultdict

from dicow_runs import aligned_path, base, conditions, reference_path, root
from native_speaker_batches import cut_speakers


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--completed-prefix', type=int, default=448)
parser.add_argument('--shared-from', type=int, default=384)
parser.add_argument('--output',type=Path,default=base/'evidence/inputs/dicow-mixture-runtime-estimate.json')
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
    runtime=json.loads((attempt/'decode/runtime.json').read_bytes())
    origin=attempt/'decode/batch-origins.jsonl'
    modes=([json.loads(line)['mode'] for line in origin.read_bytes().splitlines()] if origin.is_file() else [])
    if modes and (len(modes)!=16 or any(m!='raw' for m in modes)):
        continue
    measurements.append(dict(start=start, seconds=duration, command_sha256=sha(command),
                             runtime_source=runtime['source'],batch_modes=modes,
                             score_sha256=score['sha256'], log_sha256=sha(attempt/'decode.log')))

requests = sum(i['speakers'] for v in jobs.values() for i in v['inputs'].values())
covered={}
wall_times=defaultdict(list)
for dataset in jobs:
    for role in ('primary','independent'):
        for mode in ('oracle','diar'):
            name=(f'dicow-{dataset}-{mode}-ctc-native' if role=='primary' else f'dicow-independent-{dataset}-{mode}-native')
            seen=set()
            groups=[]
            for group in sorted((root/'outputs'/name).glob('group-*')):
                receipts=list(group.glob('attempt-*/completed.json'))
                if not receipts: continue
                assert len(receipts)==1,(group,receipts)
                receipt=receipts[0]
                score=json.loads(receipt.read_bytes())
                assert sha(receipt.parent/score['report'])==score['sha256']
                cutset=receipt.parent/('diarization.jsonl.gz' if mode=='diar' else 'reference.jsonl.gz')
                with gzip.open(cutset,'rt') as stream: cuts=[json.loads(line) for line in stream]
                batch={(cut['id'],spk) for cut in cuts for spk in cut_speakers(cut)}
                assert batch and not seen.intersection(batch)
                seen.update(batch)
                entry=dict(group=group.name,cuts=len(cuts),speaker_requests=len(batch),receipt_sha256=sha(receipt))
                groups.append(entry)
                attempt=receipt.parent
                if (attempt/'reused-group.json').exists():
                    continue
                origins=attempt/'decode/batch-origins.jsonl'
                if origins.is_file():
                    rows=[json.loads(line) for line in origins.read_bytes().splitlines()]
                    if len(rows)!=(len(batch)+1)//2 or any(row['mode']!='raw' for row in rows):
                        continue
                runtime_path=attempt/'decode/runtime.json'
                runtime=json.loads(runtime_path.read_bytes())
                source=Path(runtime['source']).name
                command=attempt/'command.json'
                seconds=(receipt.stat().st_mtime_ns-command.stat().st_mtime_ns)/1e9
                assert seconds>0
                entry['raw_group_timing']=dict(seconds=seconds,command_sha256=sha(command),
                    runtime_sha256=sha(runtime_path),source=source,
                    origins_sha256=sha(origins) if origins.is_file() else None)
                wall_times[(dataset,role,mode,source)].append((seconds,len(batch)))
            if groups: covered[name]=groups
completed_requests=sum(g['speaker_requests'] for groups in covered.values() for g in groups)
remaining=2*requests-completed_requests
rates = dict(earlier_groups_median=median(r['seconds'] for r in measurements if r['start'] < args.shared_from),
             shared_groups_mean=mean(r['seconds'] for r in measurements if r['start'] >= args.shared_from))
runtimes={}
for source in sorted({r['runtime_source'] for r in measurements}):
    durations=[r['seconds'] for r in measurements if r['runtime_source']==source]
    runtimes[source]=dict(groups=len(durations),min_seconds=min(durations),median_seconds=median(durations),
                          max_seconds=max(durations),estimated_remaining_hours=remaining*median(durations)/(32*3600))
rate_by_split=[]
for (dataset,role,mode,source),durations in sorted(wall_times.items()):
    times,counts=zip(*durations)
    seconds_per_request=sum(times)/sum(counts)
    observed=covered[f'dicow-{dataset}-{mode}-ctc-native' if role=='primary' else f'dicow-independent-{dataset}-{mode}-native']
    remaining_split=jobs[dataset]['inputs']['diarizen' if mode=='diar' else 'oracle']['speakers']-sum(g['speaker_requests'] for g in observed)
    assert remaining_split>=0
    rate_by_split.append(dict(dataset=dataset,environment=role,mask=mode,ctc=source,
        raw_groups=len(times),timed_requests=sum(counts),elapsed_seconds=sum(times),
        seconds_per_request=seconds_per_request,requests_per_hour=3600/seconds_per_request,
        remaining_requests=remaining_split,projected_remaining_hours=remaining_split*seconds_per_request/3600))
report = dict(measured_by_runtime=runtimes,measured_by_dataset=rate_by_split,datasets=jobs, unique_mixtures=sum(d['mixtures'] for d in jobs.values()), first_pass_speaker_requests=requests,
              completed_groups=covered,completed_speaker_requests=completed_requests,measured_single_speaker_prefix=args.completed_prefix, shared_from=args.shared_from, groups=measurements,
              seconds_per_32_speaker_requests=rates, projected_remaining_speaker_requests=remaining,
              projected_days={k:remaining*v/(32*86400) for k,v in rates.items()},
              assumptions=['Uses the first pass speaker counts again for independent diarization.',
                           'Wall time from the on-device attempt command to the verified score includes loading and scoring.',
                           'One-speaker decoding time per request is extrapolated to other durations, speaker counts and batch shapes.',
                           'GPU queue waits, meeting datasets and the other models are outside this estimate.'])
dest = args.output
dest.write_text(json.dumps(report, indent=2) + '\n')
print(report['unique_mixtures'], requests, remaining, report['projected_days'])
