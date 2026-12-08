"""Optimizer-boundary recovery for the pinned single-process accumulated trainer."""
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
from types import ModuleType

import numpy as np
import torch
from replica_accumulation import InterleavedRanks, ReplicaState


TRAIN_SHA256 = 'aa7c81296b65114265b6119adc02e2cdddb9f1d6e3e4801d2841f7077bbab104'
_trainer_directory_fds = set()


def _close_inherited_writer_locks():
    # flock belongs to the open file description. A loader fork must drop its
    # copy immediately, including when the trainer subsequently dies by SIGKILL.
    for fd in _trainer_directory_fds:
        os.close(fd)
    _trainer_directory_fds.clear()


os.register_at_fork(after_in_child=_close_inherited_writer_locks)


class EpochOrder:
    """Let DataLoader draw its worker base seed before drawing the official permutation."""

    def __init__(self, sampler, order, offset):
        self.sampler = sampler
        self.order = order
        self.offset = offset

    def __iter__(self):
        if self.order is None:
            self.order = list(self.sampler)
        return iter(self.order[self.offset:])

    def __len__(self):
        return max(0, len(self.sampler) - self.offset)


def capture_rng(device):
    name, keys, position, gaussian, cached = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': (name, keys.tolist(), position, gaussian, cached),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    }


def restore_rng(state, device):
    random.setstate(state['python'])
    name, keys, position, gaussian, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], device)


class MidEpochRun:
    def __init__(self, args, every):
        if args.distributed or args.data_parallel or getattr(args, 'gradient_accumulation_steps', 1) <= 1:
            raise ValueError('Mid-epoch recovery requires single-device accumulation_steps > 1')
        self.args = args
        self.every = every
        self.directory = Path(args.exp_dir)
        self.partial = self.directory / 'mid-epoch.pt'
        self.temp = self.directory / '.mid-epoch.tmp'
        self.config = json.loads((self.directory / 'config.json').read_text())
        self.replicas = None

    def __enter__(self):
        # One writer owns both the recovery file and the pending official epoch.
        self.dir_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(self.dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.temp.unlink(missing_ok=True)
            _trainer_directory_fds.add(self.dir_fd)
        except BaseException:
            os.close(self.dir_fd)
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.temp.unlink(missing_ok=True)
        finally:
            _trainer_directory_fds.discard(self.dir_fd)
            os.close(self.dir_fd)

    def publish(self, path):
        with self.temp.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(self.temp, path)
        os.fsync(self.dir_fd)

    def begin_epoch(self, epoch, loader, total, model, optimizer, scheduler, scaler):
        import pyroomacoustics as pra

        self.epoch = epoch
        self.loader = loader
        self.total = total
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.accumulation = int(self.args.gradient_accumulation_steps)
        self.protocol = {
            'config': self.config, 'torch': str(torch.__version__), 'device': str(self.args.device),
            'blocks': os.environ.get('SPATEX_CKPT_BLOCKS', '1'), 'scaler_enabled': scaler.is_enabled(),
            'dataset_size': len(loader.dataset), 'batch_size': loader.batch_size, 'workers': loader.num_workers,
            'total_batches': total, 'n_test_items': self.args.n_test_items,
            'room_renderer': {'version': str(pra.__version__), 'num_threads': pra.constants.get('num_threads')},
        }
        state = None
        if self.partial.exists():
            state = torch.load(self.partial, map_location='cpu', weights_only=True)
            if state['version'] != 1:
                raise ValueError('Unsupported SPATEX mid-epoch checkpoint version')
            if state['epoch'] < epoch and (self.directory / f"{state['epoch']}.pt").is_file():
                # The previous process died between publishing its epoch and retiring its sidecar.
                self.partial.unlink()
                state = None
            elif state['epoch'] != epoch or state['protocol'] != self.protocol:
                raise ValueError('SPATEX mid-epoch checkpoint epoch or training configuration mismatch')

        self.start = 0
        metrics = (0.0, 0.0, 0)
        order = None
        self.saved_generator = None
        if state is not None:
            self.start = state['next_batch']
            order = state['order']
            if not (0 < self.start <= total and (self.start == total or self.start % self.accumulation == 0)
                    and state['metric_count'] == self.start and state['pending_microbatches'] == 0):
                raise ValueError('Invalid SPATEX optimizer boundary or metric count')
            valid_order = (order == list(loader.sampler) if isinstance(loader.sampler, InterleavedRanks)
                           else sorted(order) == list(range(len(loader.dataset))))
            if not valid_order:
                raise ValueError('Invalid SPATEX epoch permutation')
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            scaler.load_state_dict(state['scaler'])
            restore_rng(state['rng'], self.args.device)
            self.saved_generator = state['loader_generator']
            if self.replicas is not None:
                streams = state['replica_rng']
                if len(streams) != self.accumulation:
                    raise ValueError('Missing SPATEX rank RNG states')
                self.replicas.generators = streams
            metrics = state['metric_sum'], state['metric_count'], state['skipped']
            logging.info('Resuming epoch %d after %d/%d microbatches', epoch, self.start, total)

        self.order = EpochOrder(loader.sampler, order, self.start * loader.batch_size)
        loader.batch_sampler.sampler = self.order
        return metrics

    def batches(self):
        # Workers start with the official epoch base seed. Fixed-4 scenes themselves
        # are seeded by (seed, epoch, index), independent of the worker assignment.
        iterator = iter(self.loader)
        if self.saved_generator is not None:
            self.loader.generator.set_state(self.saved_generator)
        return enumerate(iterator, start=self.start)

    def boundary(self, next_batch, metric_sum, metric_count, skipped):
        if self.every == 0:
            return
        group = (next_batch + self.accumulation - 1) // self.accumulation
        if group % self.every and next_batch != self.total:
            return
        if any(p.grad is not None for p in self.model.parameters()):
            raise RuntimeError('SPATEX checkpoint reached with pending gradients')
        state = {
            'version': 1, 'protocol': self.protocol, 'epoch': self.epoch, 'next_batch': next_batch,
            'global_step': max((int(s['step']) for s in self.optimizer.state.values() if 'step' in s), default=0),
            'pending_microbatches': 0, 'metric_sum': metric_sum, 'metric_count': metric_count, 'skipped': skipped,
            'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(), 'scaler': self.scaler.state_dict(),
            'order': self.order.order, 'loader_generator': self.loader.generator.get_state(),
            'rng': capture_rng(self.args.device),
        }
        if self.replicas is not None:
            state['replica_rng'] = self.replicas.generators
        torch.save(state, self.temp)
        self.publish(self.partial)
        logging.info('Saved mid-epoch checkpoint epoch=%d next_batch=%d/%d', self.epoch, next_batch, self.total)

    def finish_epoch(self, checkpoint_file):
        # A numbered checkpoint is the full driver's epoch-complete marker.
        self.publish(checkpoint_file)
        self.partial.unlink(missing_ok=True)
        os.fsync(self.dir_fd)
        logging.info('Saved checkpoint at %s', checkpoint_file)
        # The same loader is reused across epochs; restore its full length.
        self.loader.batch_sampler.sampler = self.loader.sampler

    def log_scalars(self, writer, group, metrics):
        from tensorboardX.proto.event_pb2 import Event
        from tensorboardX.record_writer import RecordWriter
        from tensorboardX.summary import scalar

        # Preserve the release's child streams and tags. Replaying validation
        # replaces this epoch's event in each stream before the numbered commit.
        root = Path(writer.logdir)
        wall = time.time()
        for name, value in metrics.items():
            stream = root / group / name
            stream.mkdir(parents=True, exist_ok=True)
            dest = stream / f'events.out.tfevents.recovery-{self.epoch:08d}'
            tmp = stream / '.pending-scalar'
            record = RecordWriter(str(tmp))
            try:
                record.write(Event(wall_time=wall, file_version='brain.Event:2').SerializeToString())
                event = Event(wall_time=wall, step=self.epoch, summary=scalar(group, value))
                record.write(event.SerializeToString())
            finally:
                record.close()
            with tmp.open('rb') as f:
                os.fsync(f.fileno())
            os.replace(tmp, dest)
            fd = os.open(stream, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def run_official(root, every, after_epoch):
    """Insert hooks in memory. The official CLI, math, validation and history own the run."""
    path = Path(root) / 'src/training/train.py'
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != TRAIN_SHA256:
        raise RuntimeError('Unsupported SPATEX train.py for mid-epoch recovery (expected revision 9d0cd2d5)')
    source = source.decode()
    hooks = [
        ('    train_sampler = None', '''    replica_count = int(getattr(args, 'single_device_ddp_ranks', 0))
    train_sampler = None
    if replica_count:
        if distributed or args.data_parallel or not (replica_count == args.batch_size ==
                                                     int(args.gradient_accumulation_steps)):
            raise ValueError('Single-device DDP replay needs one scene per logical rank')
        train_sampler = InterleavedRanks(data_train, replica_count, int(args.random_seed))'''),
        ('    val_sampler = None', '''    val_sampler = (InterleavedRanks(data_val, replica_count, int(args.validation_seed), shuffle=False)
                   if replica_count else None)'''),
        ('    eval_batch_size = args.eval_batch_size\n', '''    eval_batch_size = args.eval_batch_size
    if replica_count:
        if eval_batch_size % replica_count:
            raise ValueError('Validation batch must divide evenly across logical ranks')
        eval_batch_size //= replica_count
'''),
        ('            if distributed and train_sampler is not None:', '''            if replica_count:
                seeds = [_process_seed(current_epoch_seed, r) for r in range(replica_count)]
                recovery.replicas = ReplicaState(device, seeds, model)
            if train_sampler is not None:'''),
        ('            group_start = batch_idx // accumulation_steps', '''            if recovery.replicas is not None:
                recovery.replicas.begin(batch_idx)
            group_start = batch_idx // accumulation_steps'''),
        ('            scaler.scale(loss_value / float(group_size)).backward()', '''            backward_loss = loss_value if recovery.replicas is not None else loss_value / float(group_size)
            scaler.scale(backward_loss).backward()
            if recovery.replicas is not None:
                recovery.replicas.finish(batch_idx)'''),
        ('            if batch_idx - group_start + 1 == group_size:\n                scaler.unscale_(optimizer)',
         '''            if batch_idx - group_start + 1 == group_size:
                if recovery.replicas is not None:
                    # DDP reduces gradients after the per-rank backward pass.
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(group_size)
                scaler.unscale_(optimizer)'''),
        ("args.writer.add_scalars('Train', curr_train_metrics, epoch)",
         "recovery.log_scalars(args.writer, 'Train', curr_train_metrics)"),
        ("args.writer.add_scalars('Val', curr_test_metrics, epoch)",
         "recovery.log_scalars(args.writer, 'Val', curr_test_metrics)"),
        ('        train(network, args)', '        with MidEpochRun(args, every) as recovery:\n            train(network, args)'),
        ("{'accumulation_steps': accumulation_steps}", "{'accumulation_steps': accumulation_steps, 'scheduler': lr_scheduler}"),
        ('max_nonfinite_gradient_skips_per_epoch=0, accumulation_steps=1):',
         'max_nonfinite_gradient_skips_per_epoch=0, accumulation_steps=1, scheduler=None):'),
        ('    metric_sum = 0.0\n    metric_count = 0.0\n    skipped = 0',
         '    metric_sum, metric_count, skipped = recovery.begin_epoch(\n'
         '        epoch, train_loader, total, model, optimizer, scheduler, scaler)'),
        ('        for batch_idx, batch in enumerate(train_loader):\n            if batch_idx >= total:',
         '        t.update(recovery.start)\n        for batch_idx, batch in recovery.batches():\n            if batch_idx >= total:'),
        ('                            skipped += 1', '                            skipped += 1\n'
         '                            recovery.boundary(batch_idx + 1, metric_sum, metric_count, skipped)'),
        ('                model.zero_grad()\n            t.set_postfix', '                model.zero_grad()\n'
         '                recovery.boundary(batch_idx + 1, metric_sum, metric_count, skipped)\n            t.set_postfix'),
        ('utils.save_checkpoint(\n                    checkpoint_file, epoch,',
         'utils.save_checkpoint(\n                    str(recovery.temp), epoch,'),
        ('                logging.info("Saved checkpoint at %s" % checkpoint_file)', ''),
        ('                utils.save_graph(train_metrics, val_metrics, args.exp_dir, args.epochs)',
         '                utils.save_graph(train_metrics, val_metrics, args.exp_dir, args.epochs)\n'
         '                recovery.finish_epoch(checkpoint_file)\n                after_epoch()'),
    ]
    for original, replacement in hooks:
        if source.count(original) != 1:
            raise RuntimeError(f'Expected exactly one official trainer hook at {original!r}')
        source = source.replace(original, replacement)

    main = ModuleType('__main__')
    main.__dict__.update(__file__=str(path), MidEpochRun=MidEpochRun, every=every, after_epoch=after_epoch,
                         ReplicaState=ReplicaState, InterleavedRanks=InterleavedRanks)
    previous = sys.modules['__main__']
    try:
        sys.modules['__main__'] = main
        exec(compile(source, str(path), 'exec'), main.__dict__)
    finally:
        sys.modules['__main__'] = previous
