"""Reuse frozen, deterministic audio encoder outputs across physical inputs in the same worker."""
from collections import OrderedDict
import json
import os
import time

import torch


def install(tower, folder, device, revision, digest):
    forward = tower.forward
    entries = OrderedDict()
    capacity = 2 * 2**30
    storage = hits = calls = 0
    enabled = True
    verified = False
    path = folder / 'reuse.jsonl'
    from gemma_journal import read_commits
    rows, _, _ = read_commits(folder.parent / 'commits.jsonl')
    start_step = rows[-1]['step'] if rows else 0

    def record(**values):
        row = dict(pid=os.getpid(), start_step=start_step, revision=revision, calls=calls,
                   hits=hits, entries=len(entries), host_bytes=storage, **values)
        with path.open('a') as stream:
            stream.write(json.dumps(row) + '\n')

    def unchanged(cpu, cuda):
        return torch.equal(cpu, torch.get_rng_state()) and torch.equal(cuda, torch.cuda.get_rng_state(device))

    def cached(*args, **kwargs):
        nonlocal storage, hits, calls, enabled, verified
        if not enabled or kwargs or len(args) != 2 or not all(isinstance(a, torch.Tensor) for a in args):
            return forward(*args, **kwargs)
        if tower.training or any(a.requires_grad for a in args) or any(p.requires_grad for p in tower.parameters()):
            return forward(*args, **kwargs)
        calls += 1
        inputs = tuple((tuple(a.shape), a.stride(), str(a.dtype), str(a.device), digest(a)) for a in args)
        key = (inputs, torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda'),
               torch.is_inference_mode_enabled(), torch.backends.cuda.matmul.allow_tf32,
               torch.backends.cudnn.allow_tf32)
        saved = entries.get(key)
        if saved is not None:
            entries.move_to_end(key)
            hits += 1
            tick = time.monotonic()
            restored = tuple(t.to(device) for t in saved)
            if not verified:
                torch.cuda.synchronize(device)
                read_seconds = time.monotonic() - tick
                cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state(device)
                tick = time.monotonic()
                native = forward(*args)
                torch.cuda.synchronize(device)
                native_seconds = time.monotonic() - tick
                same = len(native) == len(restored) and all(a.dtype == b.dtype and a.device == b.device
                    and torch.equal(a,b) for a,b in zip(native, restored))
                stable = unchanged(cpu, cuda)
                enabled = verified = same and stable
                if not enabled:
                    entries.clear()
                    storage = 0
                record(event='first_repeat', outputs_equal=same, unchanged_rng=stable, inputs=[i[-1] for i in inputs],
                       native_outputs=[digest(t) for t in native], restored_outputs=[digest(t) for t in restored],
                       native_seconds=native_seconds, restore_seconds=read_seconds)
                return restored if enabled else native
            if calls % 1024 == 0:
                record(event='usage')
            return restored

        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        native = forward(*args)
        if not unchanged(cpu, cuda) or not isinstance(native, tuple) or len(native) != 2 or any(
                t.requires_grad or t.device != args[0].device for t in native):
            enabled = False
            entries.clear()
            storage = 0
            record(event='native_output_or_rng_changed')
            return native
        size = sum(t.numel() * t.element_size() for t in native)
        if size <= capacity:
            while storage + size > capacity:
                _, old = entries.popitem(last=False)
                storage -= sum(t.numel() * t.element_size() for t in old)
            entries[key] = tuple(t.detach().to('cpu', copy=True) for t in native)
            storage += size
        if calls % 1024 == 0:
            record(event='usage')
        return native

    tower.forward = cached
