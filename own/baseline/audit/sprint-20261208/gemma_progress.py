"""Bind an atomic checkpoint to its actual curriculum draws and the saved development generations."""
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'final-20261206'))
import gemma
from gemma_journal import read_commits


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return torch.load(path, weights_only=False, mmap=True, map_location='cpu')


def verify(path, arrival):
    saved = read(path)
    origin = gemma.OUT/'checkpoints/t1-first-02000.pt'
    old = read(origin)
    history = saved['history']
    step = saved['global_step']
    assert old['history'] == history[:2000] and 2000 <= arrival <= step
    assert saved['revision'] == old['revision'] and saved['next_sample'] == 8 * step == 8 * len(history)
    for key in ('lora','proj'):
        assert set(saved[key]) == set(old[key])
        assert all(torch.isfinite(x).all() for x in saved[key].values())
        assert any(not torch.equal(x,old[key][name]) for name,x in saved[key].items())
    moments = saved['opt']['state']
    assert set(moments) == set(old['opt']['state'])
    assert all(int(v['step']) == step and torch.isfinite(v['exp_avg']).all() and
               torch.isfinite(v['exp_avg_sq']).all() for v in moments.values())
    assert all(saved['rng'][key] is not None for key in ('cpu','cuda','python','numpy'))
    store = gemma.M.Store('train')
    gemma.repair_training_questions(store)
    gemma.complete_training_pools(store)
    counts = Counter()
    since_arrival = Counter()
    stages = gemma.sampler(store)
    # The trainer logs a step just after renaming its checkpoint.
    for _ in range(10):
        journal = read_commits(gemma.OUT/'commits.jsonl')[0]
        if journal and journal[-1]['step'] >= step:
            break
        time.sleep(0.25)
    logged = {row['step']:row for row in journal}
    position = 0
    for stage, examples in enumerate(stages,1):
        for j in range(len(examples)//8):
            if position == step:
                break
            row = history[position]
            batch = examples[8*j:8*j+8]
            n = Counter(store.scenes[s]['qa'][q]['task'] for s,q in batch)
            assert row['stage'] == stage and row['step'] == position + 1
            assert list(map(tuple,row['samples'])) == batch
            assert row['lr'] == 4e-5*(1-j/(len(examples)//8))
            if position >= 2000:
                assert row['task_counts'] == logged[position+1]['task_counts'] == n
            counts.update(n)
            if position >= arrival:
                since_arrival.update(n)
            position += 1
    assert position == step and saved['opt']['param_groups'][0]['lr'] == history[-1]['lr']
    flat = [entry for stage in stages for entry in stage]
    group = {t:counts[t] for t in ('T1','T2','T3','T4')}
    return dict(step=step, arrival_step=arrival, sha256=sha(path), origin_sha256=sha(origin),
                model_revision=saved['revision'], lora_tensors=len(saved['lora']), projector_tensors=len(saved['proj']),
                adam_states=len(moments), task_presentations=group, task_presentations_since_arrival={
                    t:since_arrival[t] for t in group}, next_sample=step*8, next_batch=flat[step*8:step*8+8],
                lr=history[-1]['lr'], train_seconds_from_2000=sum(r['seconds'] for r in history[2000:]),
                train_seconds_from_arrival=sum(r['seconds'] for r in history[arrival:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arrival', type=int)
    parser.add_argument('--checkpoint', type=Path, default=gemma.OUT/'resume.pt')
    parser.add_argument('--output', type=Path, default=HERE/'gemma-progress.json')
    args = parser.parse_args()
    with TemporaryDirectory(dir=gemma.OUT) as tmp:
        # The trainer replaces resume.pt atomically. Pin one inode through readback, hash and archival.
        path = Path(tmp)/'readback.pt'
        os.link(args.checkpoint, path)
        report = verify(path, args.arrival)
        archive = gemma.OUT/'checkpoints'/f"t1-first-{report['step']:05d}.pt"
        if archive.exists():
            assert sha(archive) == report['sha256']
        else:
            os.link(path, archive)
        report['archive'] = str(archive.relative_to(HERE.parents[1]))
        output=args.output
        pending=output.with_suffix('.pending')
        pending.write_text(json.dumps(report, indent=2)+'\n')
        pending.replace(output)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
