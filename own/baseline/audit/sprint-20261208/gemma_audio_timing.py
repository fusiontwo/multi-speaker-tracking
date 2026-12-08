"""Compare adjacent 128-update windows at the frozen audio-staging handoff."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import fmean, median


HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / 'final-20261206/gemma'
TASKS = ('T1', 'T2', 'T3', 'T4')


def summarize():
    measurement = TRAIN / 'audio-host/comparison-0.json'
    first = json.loads(measurement.read_bytes())
    assert first['same_rng'] and first['same_outputs'] and first['native_outputs'] == first['staged_outputs']
    boundary = first['last_committed_step']
    committed = {row['step']: row for row in map(json.loads, (TRAIN / 'commits.jsonl').read_bytes().splitlines())}
    windows = {}
    grouped = {}
    for label, start in [('before', boundary - 127), ('after', boundary + 1)]:
        steps = [committed[n] for n in range(start, start + 128)]
        seconds = [r['train'] for r in steps]
        draws = Counter()
        groups = defaultdict(list)
        for r in steps:
            key = tuple(r['task_counts'].get(t, 0) for t in TASKS)
            assert sum(key) == 8
            groups[key].append(r['train'])
            draws.update(r['task_counts'])
        grouped[label] = groups
        windows[label] = dict(first=steps[0]['step'], last=steps[-1]['step'], updates=len(steps),
                              task_presentations=dict(draws), mean_train_seconds=fmean(seconds),
                              median_train_seconds=median(seconds),
                              journal_rows_sha256=hashlib.sha256(json.dumps(steps, sort_keys=True).encode()).hexdigest())
    before, after = grouped['before'], grouped['after']
    common = sorted(before.keys() & after.keys())
    weights = {k: min(len(before[k]), len(after[k])) for k in common}
    total = sum(weights.values())
    matched = dict(task_compositions=len(common), matched_updates_per_window=total)
    for name, group in grouped.items():
        matched[name + '_weighted_mean_train_seconds'] = sum(weights[k] * fmean(group[k]) for k in common) / total
    return dict(boundary=boundary, comparison_sha256=hashlib.sha256(measurement.read_bytes()).hexdigest(),
                avoided_weight_copy_bytes_per_update=first['host_bytes'] * 8, windows=windows,
                identical_task_count_comparison=matched)


if __name__ == '__main__':
    result = summarize()
    print(json.dumps(result, indent=2))
