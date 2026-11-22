"""Measure wall-clock intervals between logged updates within one training process."""
import csv
import json
from itertools import groupby, pairwise
from pathlib import Path

import numpy as np

from evaluation.io import digest
from scripts.serial_experiments import save


ROOT = Path('results/metrics')
INPUTS = {
    'small_local_source': ROOT / 'spatialnet_full_source_local/progress.jsonl',
    'small_source_after_restart': ROOT / 'spatialnet_full_source_recovery/progress.jsonl',
    'large_source_after_restart': ROOT / 'spatialnet_large_full_source/progress.jsonl',
}


def main():
    table = Path('results/tables/spatialnet_training_intervals.csv')
    samples = []
    observations = []
    for profile, path in INPUTS.items():
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for attempt, group in groupby(records, lambda r: r['attempt_started_unix']):
            intervals = []
            for first, last in pairwise(group):
                if first['epoch'] != last['epoch']:
                    continue
                steps = last['update'] - first['update']
                elapsed = last['wall_seconds'] - first['wall_seconds']
                if steps <= 0 or elapsed <= 0:
                    raise ValueError(f'Nonmonotonic training log in {path}')
                intervals.append(dict(profile=profile, attempt=attempt, epoch=last['epoch'],
                                      first_update=first['update'], last_update=last['update'],
                                      steps=steps, wall_seconds=elapsed, seconds_per_update=elapsed/steps))
            if not intervals:
                continue
            samples.extend(intervals)
            values = [r['seconds_per_update'] for r in intervals]
            observations.append(dict(profile=profile, attempt=attempt, intervals=len(values),
                first_update=intervals[0]['first_update'], last_update=intervals[-1]['last_update'],
                updates=sum(r['steps'] for r in intervals), wall_seconds=sum(r['wall_seconds'] for r in intervals),
                seconds_per_update_p10_p50_p90=np.quantile(values,[.1,.5,.9]).tolist()))
    if not samples:
        raise ValueError('No within-process measurement intervals')
    with table.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    folder = ROOT / 'spatialnet_training_timing'
    folder.mkdir(exist_ok=True)
    save(folder/'summary.json',dict(input_sha256={name:digest(path) for name,path in INPUTS.items()},
        table_sha256=digest(table), groups=observations, implementation_sha256=digest(__file__),
        profiles_without_intervals=sorted(set(INPUTS)-{row['profile'] for row in observations}),
        scope='Within-process training wall time including data waits, rendering, optimizer and checkpoint writes. '
              'Each observation spans consecutive logged updates within one epoch and attempt. The first and last unlogged '
              'steps, validation, interrupted attempts without two records, and time between processes are excluded. '
              'Resumed updates may overlap earlier step IDs and must not be summed as independent progress. '
              'No estimate of author hardware time or convergence. Quantiles describe observed interval-average rates.'))


if __name__=='__main__':
    main()
