"""Commit each optimizer group and each native dev-clean evaluation batch of Gate 4."""
import fcntl
import hashlib
import itertools
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@contextmanager
def atomic(path):
    temp = path.with_name('.' + path.name + '.tmp')
    try:
        with temp.open('wb') as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    with atomic(path) as stream:
        stream.write((json.dumps(value, allow_nan=False, indent=1) + '\n').encode())


def shuffled_order(torch, count, seed, required):
    driver = torch.utils.data.DataLoader(range(count), batch_size=None, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    order = list(itertools.islice(driver, required))
    if len(set(order)) != required:
        raise ValueError('Gate 4 ordered sample IDs are incomplete or repeat')
    return order


def recorded_skips(updates, initial):
    for old, new in zip([initial] + updates, updates):
        if new not in (old, old + 1):
            raise ValueError('Adam counter did not match a consumed accumulation group')
    return len(updates) - (updates[-1] - initial if updates else 0)


def completed_validation(rows, n, size):
    cursor = 0
    for row in rows:
        ids = list(range(cursor, min(cursor + size, n)))
        if not ids or row['ids'] != ids:
            raise ValueError('Non-contiguous Gate 4 validation roster')
        cursor += len(ids)
    return cursor


def validation_digest(rows):
    data=json.dumps(rows,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def validate(model, net, dataset, n, device, progress, binding):
    import numpy as np
    import torch
    from src.training.dataset import array_agnostic_collate_fn
    from src.training.eval import test_epoch

    rows = []
    if progress.exists():
        saved = json.loads(progress.read_bytes())
        if saved['binding'] != binding or saved['rows_sha256'] != validation_digest(saved['rows']):
            raise ValueError('Validation rows refer to another model or evaluation')
        rows = saved['rows']
    size = 8
    cursor = completed_validation(rows, n, size)
    if cursor < n:
        pending = torch.utils.data.Subset(dataset, range(cursor, n))
        loader = torch.utils.data.DataLoader(pending, batch_size=size, collate_fn=array_agnostic_collate_fn,
                                             generator=torch.Generator().manual_seed(42), num_workers=3, pin_memory=True)
        started_batch = time.monotonic()
        for batch in loader:
            ids = list(range(cursor, min(n, cursor + size)))
            assert len(ids) == batch['mixture'].shape[0]
            sums, counts = {}, {}

            def metrics(*args, **kwargs):
                values = net.metrics(*args, **kwargs)
                for key, val in values.items():
                    arr = np.asarray(val, dtype=np.float64).reshape(-1)
                    sums[key], counts[key] = float(arr.sum()), int(arr.size)
                return values

            avg = test_epoch(model, device, [batch], None, metrics, is_main_process=False,
                             use_amp=True, amp_dtype=torch.float16, fail_on_nonfinite=True)
            sums['loss'], counts['loss'] = float(avg['loss']), 1
            assert set(avg) == set(counts) and all(math.isfinite(x) for x in sums.values())
            rows.append(dict(ids=ids, sums=sums, counts=counts, evaluation_seconds=time.monotonic()-started_batch))
            write_json(progress, dict(binding=binding, rows=rows, rows_sha256=validation_digest(rows)))
            cursor += len(ids)
            started_batch = time.monotonic()
    assert completed_validation(rows, n, size) == n
    sums, counts = {}, {}
    for row in rows:
        for key, value in row['sums'].items():
            sums[key] = sums.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + row['counts'][key]
    return {k: sums[k] / counts[k] if counts[k] else 0.0 for k in sums}


def run(a, device, gates):
    import torch
    import mid_epoch
    from src.helpers import utils
    from src.training import train
    from src.training.dataset import LibriSpeechTSEDataset, array_agnostic_collate_fn

    if a.chunks <= 0 or a.chunk <= 0 or a.chunk % 8 or a.val_scenes <= 0:
        raise ValueError('Gate 4 requires whole accumulation groups and a validation roster')
    output = Path(a.out).resolve()
    folder = output.parent
    prefix = output.stem
    state_file = folder / (prefix + '-resume.pt')
    with (folder / (prefix + '.lock')).open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gates.overlay.apply_block_checkpointing()
        p, ds, model, net = gates.build(device)
        opt, scaler = gates.make_optim_scaler(p, model, net, device)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, **p.lr_sched)
        parent = Path(gates.CFG).parent / '1.pt'
        expected = '35e6745b525d733f2cb791e4a48bdc78d66f94641e1d1fbc0cbfe5e6283ddbb6'
        if digest(parent) != expected:
            raise ValueError('Gate 4 parent checkpoint differs from the registered epoch-1 checkpoint')
        utils.load_checkpoint(str(parent), model, optim=opt, lr_sched=scheduler, scaler=scaler)
        def adam_step():
            values = {int(v['step']) for v in opt.state.values() if 'step' in v}
            if len(values) != 1:
                raise ValueError('Inconsistent Adam counters')
            return values.pop()
        initial = adam_step()
        assert initial == 750 and p.gradient_accumulation_steps == 8
        epoch = 2
        ds.set_epoch(epoch)
        seed = train._epoch_seed(p.random_seed, epoch)
        train.set_random_seed(seed, use_cuda=device.type == 'cuda', rank=0, deterministic=p.deterministic)
        order = shuffled_order(torch, len(ds), train._process_seed(seed, 0), a.chunk * a.chunks)
        vd = LibriSpeechTSEDataset(**dict(p.val_data, random_seed=p.validation_seed))
        assert a.val_scenes <= len(vd)
        tree = Path(gates.overlay.OFFICIAL_ROOT)
        inputs = [Path(__file__), Path(gates.__file__), Path(mid_epoch.__file__), Path(gates.CFG),
                  tree/'src/training/dataset.py', tree/'src/training/train.py', tree/'src/training/eval.py',
                  tree/'src/training/network_TACDeFTAN2.py']
        binding = dict(files={str(f.resolve()): digest(f) for f in inputs}, parent=expected, order=order,
                       gate3_sha256=os.environ.get('SPATEX_GATE3_SHA256'),
                       val_scenes=a.val_scenes, chunk=a.chunk, chunks=a.chunks, device=str(device),
                       cuda_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                       torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        updates, losses, curve, seconds = [], [], [], 0.
        group_seconds = []
        if state_file.exists():
            state = torch.load(state_file, map_location='cpu', weights_only=True)
            if state['binding'] != binding:
                raise ValueError('Gate 4 checkpoint is bound to different source, environment or inputs')
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            scaler.load_state_dict(state['scaler'])
            mid_epoch.restore_rng(state['rng'], device)
            updates, losses, curve, seconds = state['updates'], state['losses'], state['curve'], state['seconds']
            group_seconds = state['group_seconds']
            assert len(group_seconds) == len(updates)
            assert state['cursor'] == len(updates)*8 <= len(order) and len(updates) == len(losses)
            assert adam_step() == (updates[-1] if updates else initial)
            for row in curve:
                if digest(row['validation_manifest']) != row['validation_sha256']:
                    raise ValueError('Completed Gate 4 validation receipt changed')
            del state
        start = time.monotonic()
        def save():
            with atomic(state_file) as stream:
                torch.save(dict(binding=binding, cursor=len(updates)*8, global_step=adam_step(), updates=updates,
                                losses=losses, curve=curve, group_seconds=group_seconds, seconds=seconds+time.monotonic()-start,
                                model=model.state_dict(), optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                                scaler=scaler.state_dict(), rng=mid_epoch.capture_rng(device)), stream)
        if not state_file.exists():
            save()
        for stage in range(a.chunks + 1):
            stop = stage * a.chunk
            cursor = len(updates)*8
            if cursor < stop:
                remaining = torch.utils.data.Subset(ds, order[cursor:stop])
                loader = torch.utils.data.DataLoader(remaining, batch_size=1, collate_fn=array_agnostic_collate_fn,
                        generator=torch.Generator().manual_seed(train._process_seed(seed, 0)),
                        num_workers=3, pin_memory=True, worker_init_fn=train.seed_data_worker)
                iterator = iter(loader)
                while cursor < stop:
                    started_group = time.monotonic()
                    block = list(itertools.islice(iterator, 8))
                    assert len(block) == 8
                    skipped = recorded_skips(updates, initial)
                    result = train.train_epoch_accumulated(model, device, opt, block, None, None, epoch=epoch, scaler=scaler,
                            accumulation_steps=8, use_amp=p.use_amp, amp_dtype=torch.float16, is_main_process=False,
                            grad_clip_norm=p.grad_clip_norm, fail_on_nonfinite=p.fail_on_nonfinite,
                            skip_nonfinite_gradients=p.skip_nonfinite_gradients,
                            max_nonfinite_gradient_skips_per_epoch=p.max_nonfinite_gradient_skips_per_epoch-skipped)
                    updates.append(adam_step())
                    assert recorded_skips(updates, initial) <= p.max_nonfinite_gradient_skips_per_epoch
                    losses.append(float(result['loss']))
                    cursor += 8
                    group_seconds.append(time.monotonic()-started_group)
                    save()
                del iterator, loader
            if stage < len(curve):
                assert curve[stage]['scenes_after_run1'] == stop
                continue
            assert stage == len(curve) and cursor == stop
            receipt = folder / (prefix + f'-val-{stage}.json')
            # A pre-validation commit stays byte-identical across an interrupted evaluation.
            key = dict(checkpoint_sha256=digest(state_file), cursor=cursor, step=adam_step())
            values = validate(model, net, vd, a.val_scenes, device, receipt, key)
            row = dict(scenes_after_run1=stop, optimizer_steps_total=adam_step(), val=values,
                       elapsed_min=(seconds+time.monotonic()-start)/60, validation_manifest=str(receipt),
                       validation_sha256=digest(receipt))
            if stage:
                row.update(train_loss=sum(losses[-a.chunk//8:])/(a.chunk//8), scaler_scale=float(scaler.get_scale()))
            curve.append(row)
            save()
        values = [r['val']['scale_invariant_signal_noise_ratio_i'] for r in curve]
        evaluated_seconds = sum(batch['evaluation_seconds'] for point in curve for batch in
                                json.loads(Path(point['validation_manifest']).read_bytes())['rows'])
        completed = adam_step()-initial
        elapsed_train = sum(group_seconds)
        assert elapsed_train > 0 and len(group_seconds) == len(order)//8
        cgroup = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
        fs = os.statvfs(folder)
        runtime = dict(effective_batch=8, optimizer_updates=completed, optimizer_opportunities=len(group_seconds),
                       training_seconds_excluding_checkpoint_writes=elapsed_train,
                       updates_per_minute_excluding_checkpoint_writes=60*completed/elapsed_train,
                       validation_scenes=len(curve)*a.val_scenes, validation_seconds_excluding_receipt_writes=evaluated_seconds,
                       checkpoint_bytes=state_file.stat().st_size, disk_free_bytes=fs.f_bavail*fs.f_frsize,
                       cgroup_peak_bytes=int((cgroup/'memory.peak').read_text()))
        return dict(mode='val', device=str(device), start_checkpoint=str(parent), start_sha256=expected,
                    resource_measurements=runtime, gate3_sha256=binding['gate3_sha256'], renderer_sha256=digest(tree/'src/training/dataset.py'),
                    val_scenes=a.val_scenes, chunk_scenes=a.chunk, chunks=a.chunks, curve=curve, val_si_snri=values,
                    criterion='final >= +1 dB and strictly increasing between all compared points',
                    gate4_pass=values[-1]>=1.0 and all(b>a for a,b in zip(values, values[1:])),
                    sampler_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
                    resume_checkpoint=str(state_file), resume_sha256=digest(state_file),
                    wall_min=(seconds+time.monotonic()-start)/60,
                    peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None)
