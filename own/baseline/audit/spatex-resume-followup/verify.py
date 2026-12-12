"""Run in the existing spatex-train-gpu interpreter. All workers use CPU."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from importlib.metadata import version

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT = (BASE/'.artifacts/src/spatex').resolve()
LIBRI = (BASE/'.artifacts/data/librispeech-spatex-train/LibriSpeech').resolve()
OVERLAY = BASE/'tools/spatex_fixed4_compat'
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PRA_NUM_THREADS='1',
                  TORIO_USE_FFMPEG_VERSION='5', MPLBACKEND='Agg', SPATEX_OFFICIAL_ROOT=str(ROOT),
                  SPATEX_CKPT_BLOCKS='1', SPATEX_MEM_FRACTION='')
sys.dont_write_bytecode = True


def sha(b):
    return hashlib.sha256(b).hexdigest()


def json_dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def directory_locked(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def train(folder, start, fault, workers, limit, rir_threads=None):
    if workers:
        # Both sides of DataLoader's AF_UNIX connection have the same job cwd.
        # This aliases the same in-audit temp directory without exceeding sun_path.
        os.environ['TMPDIR'] = '/proc/self/cwd/tmp'
    if rir_threads is not None:
        os.environ['PRA_NUM_THREADS'] = str(rir_threads)
        import pyroomacoustics as pra
        assert pra.constants.get('num_threads') == rir_threads
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path[:0] = [str(OVERLAY), str(ROOT)]
    from src.training import dataset, network_TACDeFTAN2 as net
    import train_overlay
    # Observe only the batches actually handed to the model, independent of prefetch.
    unpack = dataset.unpack_batch
    batch_seeds = []
    epoch = start
    calls = Counter()
    def observe_batch(batch, device=None):
        nonlocal batch_seeds, epoch
        result = unpack(batch, device)
        batch_seeds = [m['sample_seed'] for m in result[-1]]
        epoch = result[-1][0]['dataset_epoch']
        return result
    dataset.unpack_batch = observe_batch
    forward = net.Net.forward
    def observe_forward(model, mixed, gt, enrol, azimuth, **kwargs):
        assert mixed.device.type == 'cpu'
        rng = sha(torch.get_rng_state().numpy().tobytes())
        output, loss = forward(model, mixed, gt, enrol, azimuth, **kwargs)
        h = hashlib.sha256()
        for x in [mixed, gt, enrol, azimuth, kwargs['mic_mask'], kwargs['mic_xyz']]:
            h.update(x.detach().contiguous().numpy().tobytes())
        row = dict(train=model.training, seeds=batch_seeds, input_sha256=h.hexdigest(), torch_rng_sha256=rng,
                   output_sha256=sha(output.detach().contiguous().numpy().tobytes()), loss=loss.detach().mean().item())
        with (folder/'trace.jsonl').open('a') as f:
            print(json.dumps(row), file=f)
        if model.training:
            calls[epoch] += 1
            if fault == 'mid' and epoch == start and calls[epoch] == 4:
                # The previous backward left one pending microbatch; last durable cursor is two.
                os.kill(os.getpid(), signal.SIGKILL)
        return output, loss
    net.Net.forward = observe_forward
    if workers:
        loader = torch.utils.data.DataLoader
        def prefetched(*args, **kw):
            original_init = kw['worker_init_fn']
            def record_worker(worker_id):
                original_init(worker_id)
                proc = Path('/proc/self/fd')
                fds = [fd.name for fd in proc.iterdir() if os.path.realpath(fd) == str(folder)]
                with (folder/'workers.jsonl').open('a') as f:
                    print(json.dumps(dict(pid=os.getpid(), parent=os.getppid(), experiment_dir_fds=fds,
                                          locked_while_trainer_alive=directory_locked(folder))), file=f)
            return loader(*args, **dict(kw, num_workers=workers, worker_init_fn=record_worker))
        torch.utils.data.DataLoader = prefetched
    if fault == 'before_epoch_publish':
        replace = os.replace
        def intercept(src, dst):
            if Path(dst) == folder/f'{start}.pt':
                os.kill(os.getpid(), signal.SIGKILL)
            return replace(src, dst)
        os.replace = intercept
    sys.argv = ['train_overlay.py', str(folder), '--start_epoch', str(start)]
    if limit:
        sys.argv.extend(['--n_test_items', limit])
    train_overlay.main()


def child_streams(folder):
    """Read every Train/Val scalar child, keeping its tag and the file containing each event."""
    from tensorboardX.proto.event_pb2 import Event
    from tensorboardX.record_writer import masked_crc32c
    root = folder/'tensorboard'
    streams, files = {}, {}
    for group in ('Train', 'Val'):
        for path in sorted((root/group).rglob('events.out.tfevents.*')):
            stream = str(path.parent.relative_to(root))
            rows = streams.setdefault(stream, [])
            steps = []
            with path.open('rb') as f:
                while header := f.read(12):
                    length, crc = struct.unpack('<QI', header)
                    assert crc == masked_crc32c(header[:8]), path
                    data = f.read(length)
                    assert len(data) == length and struct.unpack('<I', f.read(4))[0] == masked_crc32c(data), path
                    event = Event.FromString(data)
                    for value in event.summary.value:
                        assert value.HasField('simple_value'), (path, value.tag)
                        rows.append((event.step, value.tag, value.simple_value))
                        steps.append(event.step)
            files[str(path.relative_to(root))] = dict(steps=steps, inode=path.stat().st_ino)
    return {s: sorted(rows) for s, rows in streams.items()}, files


def loss_events(streams):
    return [(step, value) for step, _, value in streams['Train/loss']]


def compare(a, b):
    """Compare every checkpoint key, type, scalar and raw tensor byte; keep a compact digest per section."""
    import torch
    def walk(x, y, path):
        nonlocal tensors, max_abs
        assert type(x) is type(y), (path, type(x), type(y))
        h.update(repr((path, type(x).__name__)).encode())
        if isinstance(x, torch.Tensor):
            assert x.shape == y.shape and x.dtype == y.dtype, path
            raw = x.detach().contiguous().numpy().tobytes()
            if raw != y.detach().contiguous().numpy().tobytes():
                diffs.append(path)
                max_abs = max(max_abs, float((x.double()-y.double()).abs().max()))
            h.update(str((x.shape, x.dtype)).encode())
            h.update(raw)
            tensors += 1
        elif isinstance(x, dict):
            assert x.keys() == y.keys(), path
            for k in sorted(x, key=str):
                walk(x[k], y[k], path+[k])
        elif isinstance(x, (tuple, list)):
            assert len(x) == len(y), path
            for i, (s, t) in enumerate(zip(x,y)):
                walk(s,t,path+[i])
        else:
            if x != y:
                diffs.append(path)
                if isinstance(x, (int, float)):
                    max_abs = max(max_abs, abs(x-y))
            h.update(repr(x).encode())
    assert a.keys() == b.keys()
    sections = {}
    for key in a:
        h, tensors, diffs, max_abs = hashlib.sha256(), 0, [], 0.
        walk(a[key], b[key], [key])
        sections[key] = dict(tensor_count=tensors, reference_digest=h.hexdigest(), different_leaves=len(diffs),
                             max_abs_difference=max_abs, first_difference=diffs[:1])
    return sections


def read_ckpt(path):
    import torch
    return torch.load(path, weights_only=True, map_location='cpu')


def summary(state):
    return dict(epoch=state['epoch'], next_batch=state['next_batch'], total=state['protocol']['total_batches'],
                order=state['order'], microbatch=state['protocol']['batch_size'], workers=state['protocol']['workers'],
                global_step=state['global_step'], pending=state['pending_microbatches'], count=state['metric_count'],
                loss_sum=state['metric_sum'], skipped=state['skipped'], lr=state['optimizer']['param_groups'][0]['lr'],
                scheduler_epoch=state['scheduler']['last_epoch'], scaler=state['scaler'])


def config():
    c = json.loads((ROOT/'configs/spatex_fixed4.json').read_bytes())
    for split, count in [('train_data', 9), ('val_data', 3)]:
        c[split].update(input_dir=str(LIBRI), num_samples=count, segment_len=.064, enrollment_len=.128)
    c.update(epochs=2, fix_lr_epochs=0, batch_size=4, gradient_accumulation_steps=2, eval_batch_size=2)
    # Make real ReduceLROnPlateau exercise two reductions during three epochs.
    c['lr_sched'].update(patience=0, threshold=1e5)
    return c


def configure_work(work):
    os.environ.update({k:str(work/v) for k,v in dict(MPLCONFIGDIR='mpl', TMPDIR='tmp', XDG_CACHE_HOME='cache',
                                                     TORCH_HOME='torch', TORCHINDUCTOR_CACHE_DIR='inductor').items()})
    (work/'tmp').mkdir()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run(work):
    configure_work(work)
    sys.path.insert(0, str(ROOT))
    from src.training.dataset import _compose_sample_seed
    c = config()
    mid_epoch = OVERLAY/'mid_epoch.py'
    tested_digest = sha(mid_epoch.read_bytes())
    ref, split, prefetch = [work/s for s in ('reference', 'restart', 'prefetch')]
    for folder in (ref, split, prefetch):
        folder.mkdir()
        json_dump(folder/'config.json', c)
    def launch(folder, start, fault='', workers=0, segment=False, expect=0, limit=''):
        assert sha(mid_epoch.read_bytes()) == tested_digest
        num = len(launches)
        log = work/f'{num}.log'
        env = dict(os.environ, SPATEX_CHECKPOINT_EVERY_STEPS='0' if folder == ref else '1',
                   SPATEX_SEGMENT_EPOCHS=str(int(segment)))
        with log.open('w') as f:
            proc = subprocess.run([sys.executable, '-IB', str(Path(__file__).resolve()), 'child', str(folder), str(start),
                                   fault, str(workers), limit], env=env, cwd=work, stdout=f, stderr=f, timeout=600)
        content = log.read_text(errors='replace')
        assert sha(mid_epoch.read_bytes()) == tested_digest
        record = dict(arm=folder.name, start_epoch=start, fault=fault, num_workers=workers, exit_code=proc.returncode,
                      observations=[s for s in content.splitlines() if s.startswith(('Resuming epoch','Saved mid-epoch',
                             'LR after scheduling step', 'BlockingIOError:', 'ValueError:', 'Using device: CPU', 'Gradient accumulation:'))])
        launches.append(record)
        print(folder.name, start, fault, proc.returncode, flush=True)
        if proc.returncode not in (expect if isinstance(expect, tuple) else (expect,)):
            raise RuntimeError(content[-12000:])
        return content

    def trace(folder):
        return [json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]

    launches = []
    comparisons = {}
    def check_trace(label, actual, normal):
        assert len(actual) == len(normal), (label, len(actual), len(normal))
        counts = {key: sum(a[key] != b[key] for a,b in zip(actual,normal)) for key in normal[0]}
        first = next(((i,a,b) for i,(a,b) in enumerate(zip(actual,normal)) if a != b),None)
        comparisons[label] = dict(batches=len(normal), mismatches=counts, first_difference=first)
        print(label, counts, flush=True)
    launch(ref, 0)
    expected = trace(ref)
    assert [r['train'] for r in expected] == ([True]*5+[False]*2)*3
    launch(split, 0, segment=True)
    check_trace('uninterrupted_epoch0', trace(split), expected[:7])
    launch(split, 1, 'mid', expect=-signal.SIGKILL)
    side = split/'mid-epoch.pt'
    state = read_ckpt(side)
    mid = summary(state)
    assert (mid['next_batch'],mid['global_step'],mid['pending'],mid['count']) == (2,4,0,2)
    assert not (split/'1.pt').exists()
    check_trace('before_mid_kill', trace(split)[7:], expected[7:11])
    before = sha(side.read_bytes())
    mismatch = launch(split, 1, expect=1, limit='1')
    assert 'epoch or training configuration mismatch' in mismatch and sha(side.read_bytes()) == before
    assert len(trace(split)) == 11
    launch(split, 1, 'before_epoch_publish', expect=-signal.SIGKILL)
    check_trace('resumed_to_epoch_publication', trace(split)[11:], expected[9:14])
    end = summary(read_ckpt(side))
    assert (end['next_batch'],end['global_step'],end['count']) == (5,6,5)
    assert (split/'.mid-epoch.tmp').is_file() and not (split/'1.pt').exists()
    csv_before = sha((split/'results.csv').read_bytes())
    partial_streams, partial_files = child_streams(split)
    launch(split, 1)
    check_trace('replayed_validation_and_next_epoch', trace(split)[16:], expected[12:])
    assert not side.exists() and not (split/'.mid-epoch.tmp').exists()
    csv_equal = (ref/'results.csv').read_bytes() == (split/'results.csv').read_bytes()
    epochs = []
    for epoch in range(3):
        a, b = (read_ckpt(folder/f'{epoch}.pt') for folder in (ref, split))
        sections = compare(a,b)
        mapping = {_compose_sample_seed(c['random_seed'],epoch,i):i for i in range(9)}
        order = [mapping[seed] for row in expected[epoch*7:epoch*7+5] for seed in row['seeds']]
        assert sorted(order) == list(range(9))
        if epoch == 1:
            matches_sampler = mid['order'] == end['order'] == order
        step_set = {int(v['step']) for v in b['optim_state_dict']['state'].values()}
        assert step_set == {3*(epoch+1)}
        sched = b['lr_sched_state_dict']
        rate = b['optim_state_dict']['param_groups'][0]['lr']
        assert sched['last_epoch'] == epoch+1 and sched['_last_lr'] == [rate]
        epochs.append(dict(epoch=epoch, sample_order=order, adam_steps=sorted(step_set), lr=rate,
                           scheduler_epoch=sched['last_epoch'], train_loss=b['train_metrics']['loss'][-1],
                           val_monitor=b['val_metrics'][c['base_metric']][-1], section_comparisons=sections))
    assert epochs[0]['lr'] > epochs[1]['lr'] > epochs[2]['lr']
    ref_streams, _ = child_streams(ref)
    resumed_streams, resumed_files = child_streams(split)
    ref_steps = [0, 1, 2]
    expected_before = {k: [r for r in rows if r[0] <= 1] for k, rows in ref_streams.items()}
    replaced = [name for name, f in partial_files.items() if f['steps'] == [1] and name in resumed_files
                and f['inode'] != resumed_files[name]['inode']]
    event_check = dict(reference=ref_streams, before_publish=partial_streams, resumed=resumed_streams,
                       all_tags_steps_values_match=ref_streams==resumed_streams,
                       crashed_snapshot_matches=expected_before==partial_streams,
                       one_scalar_per_epoch=all([s for s, _, _ in rows]==ref_steps for rows in resumed_streams.values()),
                       files_after_replay={name:f['steps'] for name,f in resumed_files.items()},
                       epoch1_files_replaced=sorted(replaced))
    event_ok = ('Train/loss' in ref_streams and 'Val/loss' in ref_streams and event_check['all_tags_steps_values_match']
                and event_check['crashed_snapshot_matches'] and event_check['one_scalar_per_epoch']
                and len(resumed_files)==len(ref_steps)*len(ref_streams) and all(len(f['steps'])==1 for f in resumed_files.values())
                and {str(Path(name).parent) for name in replaced}==set(ref_streams))
    event_check['resolved'] = event_ok
    reference_events, recovered_events = loss_events(ref_streams), loss_events(resumed_streams)
    report = dict(revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                  sources={str(p.relative_to(BASE)) if p.is_relative_to(BASE) else 'spatex/'+str(p.relative_to(ROOT)):
                           sha(p.read_bytes()) for p in [ROOT/'src/training/train.py', ROOT/'configs/spatex_fixed4.json',
                           OVERLAY/'train_overlay.py', OVERLAY/'mid_epoch.py', OVERLAY/'overlay.py']},
                  backend='cpu', cpu_affinity=sorted(os.sched_getaffinity(0)), torch=version('torch'),
                  pyroomacoustics=version('pyroomacoustics'), tensorboardX=version('tensorboardX'),
                  config=c, processes=launches, mid_boundary=mid, end_boundary=end,
                  verified_epochs=epochs, mid_sampler_matches_reference=matches_sampler,
                  trace_comparisons=comparisons, csv_equal=csv_equal,
                  reference_trace=expected, split_forward_calls=len(trace(split)),
                  csv_final_sha256=sha((ref/'results.csv').read_bytes()), csv_before_epoch_publish_sha256=csv_before,
                  tensorboard_children=event_check,
                  train_loss_event_stream=dict(reference=reference_events, before_publish=loss_events(partial_streams), resumed=recovered_events,
                                               identical=reference_events==recovered_events))
    json_dump(HERE/'result.json', report)
    # Exercise lazy order materialization and worker prefetch with a short CPU-only epoch.
    launch(prefetch, 0, 'mid', workers=1, expect=-signal.SIGKILL)
    killed_at = time.monotonic()
    lock = dict(held_after_trainer_exit=directory_locked(prefetch),
                workers_at_fork=[json.loads(s) for s in (prefetch/'workers.jsonl').read_text().splitlines()])
    for worker in lock['workers_at_fork']:
        proc = Path('/proc')/str(worker['pid'])
        worker['still_has_experiment_dir_fd'] = any(os.path.realpath(proc/'fd'/n)==str(prefetch)
                                                    for n in worker['experiment_dir_fds'])
        try:
            worker['ppid_after_kill'] = next(v for v in (proc/'status').read_text().splitlines() if v.startswith('PPid:'))
        except FileNotFoundError:
            worker['ppid_after_kill'] = None
    report['prefetch_lock'] = lock
    json_dump(HERE/'result.json', report)
    pre = summary(read_ckpt(prefetch/'mid-epoch.pt'))
    launch(prefetch, 0, workers=1, segment=True, expect=(0,1))
    lock['immediate_restart_rc'] = launches[-1]['exit_code']
    if lock['immediate_restart_rc']:
        assert any('BlockingIOError' in line for line in launches[-1]['observations'])
        while directory_locked(prefetch) and time.monotonic()-killed_at < 60:
            time.sleep(.1)
        lock['free_when_checked_seconds_after_kill'] = round(time.monotonic()-killed_at, 3)
        json_dump(HERE/'result.json', report)
        assert not directory_locked(prefetch), 'A loader worker still holds the experiment lock'
        launch(prefetch, 0, workers=1, segment=True)
    p = trace(prefetch)
    check_trace('prefetch_before_mid_kill', p[:4], expected[:4])
    check_trace('prefetch_resumed', p[4:], expected[2:7])
    lock['resolved'] = (not lock['held_after_trainer_exit'] and lock['immediate_restart_rc']==0
                        and bool(lock['workers_at_fork']) and all(w['locked_while_trainer_alive']
                        and not w['experiment_dir_fds'] and not w['still_has_experiment_dir_fd'] for w in lock['workers_at_fork']))
    pre_sections = compare(read_ckpt(ref/'0.pt'), read_ckpt(prefetch/'0.pt'))
    report.update(prefetch_sampler_matches_reference=pre['order']==epochs[0]['sample_order'],
                  prefetch_sections=pre_sections, prefetch_boundary=pre, prefetch_forward_calls=len(p))
    json_dump(HERE/'result.json', report)
    sections = [e['section_comparisons'] for e in epochs] + [pre_sections]
    if (not csv_equal or not matches_sampler or not report['prefetch_sampler_matches_reference']
            or any(v['different_leaves'] for groups in sections for v in groups.values())
            or any(any(case['mismatches'].values()) for case in comparisons.values())):
        raise AssertionError('Numerical continuation differed; see result.json for the affected comparisons')
    if not event_ok or not lock['resolved']:
        raise AssertionError('Lock or TensorBoard recovery checks failed; see result.json')


def renderer_default():
    from pyroomacoustics import parameters
    # Query the installed fallback without ever rendering with that potentially larger count.
    explicit = os.environ.pop('PRA_NUM_THREADS')
    try:
        return dict(OMP_NUM_THREADS=os.environ['OMP_NUM_THREADS'], MKL_NUM_THREADS=os.environ['MKL_NUM_THREADS'],
                    host_logical_cpus=os.cpu_count(), affinity=sorted(os.sched_getaffinity(0)),
                    effective_without_PRA_NUM_THREADS=parameters.get_num_threads(),
                    parameters_py_sha256=sha(Path(parameters.__file__).read_bytes()))
    finally:
        os.environ['PRA_NUM_THREADS'] = explicit


def renderer_probe(work):
    """Try a changed renderer against a live sidecar, then resume that same run with the saved renderer."""
    configure_work(work)
    c = config()
    c['epochs'] = 0
    ref, origin, direct = [work/name for name in ('reference', 'origin', 'direct')]
    for folder in (ref, origin, direct):
        folder.mkdir()
        json_dump(folder/'config.json', c)
    implementation = OVERLAY/'mid_epoch.py'
    revision = sha(implementation.read_bytes())
    launches = []
    def launch(folder, fault, threads, expected):
        assert sha(implementation.read_bytes()) == revision
        env = dict(os.environ, SPATEX_CHECKPOINT_EVERY_STEPS='0' if folder == ref else '1', SPATEX_SEGMENT_EPOCHS='0')
        log = work/f'renderer-{len(launches)}.log'
        with log.open('w') as f:
            proc = subprocess.run([sys.executable, '-IB', str(Path(__file__).resolve()), 'child', str(folder),
                                   '0', fault, '0', '', str(threads)], cwd=work, env=env, stdout=f,
                                  stderr=subprocess.STDOUT, timeout=300)
        content = log.read_text()
        lines = [s for s in content.splitlines() if s.startswith(('Resuming epoch', 'ValueError:', 'Using device: CPU'))]
        launches.append(dict(arm=folder.name, fault=fault, effective_renderer_threads=threads,
                             returncode=proc.returncode, observations=lines))
        print('renderer', folder.name, threads, proc.returncode, flush=True)
        if proc.returncode != expected:
            raise RuntimeError(content[-12000:])
        return lines

    def trace(folder):
        return [json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]

    def snapshot(path):
        stat = path.stat()
        return dict(sha256=sha(path.read_bytes()), bytes=stat.st_size, inode=stat.st_ino, mtime_ns=stat.st_mtime_ns)

    launch(ref, '', 1, 0)
    launch(origin, 'mid', 1, -signal.SIGKILL)
    side = origin/'mid-epoch.pt'
    state = read_ckpt(side)
    initial = summary(state)
    renderer = state['protocol'].get('room_renderer')
    assert initial['next_batch'] == 2 and initial['pending'] == 0
    os.link(side, direct/'mid-epoch.pt')
    before = snapshot(side)
    prefix = trace(origin)
    observed = launch(origin, '', 2, 1)
    after = snapshot(side)
    rejection = dict(before=before, after=after, unchanged=before==after,
                     new_forward_calls=len(trace(origin))-len(prefix), existing_trace_unchanged=trace(origin)==prefix,
                     epoch_checkpoint_exists=(origin/'0.pt').exists(), temp_exists=(origin/'.mid-epoch.tmp').exists(),
                     configuration_mismatch=any('epoch or training configuration mismatch' in x for x in observed))
    assert sha((direct/'mid-epoch.pt').read_bytes()) == before['sha256']
    for dest in (origin, direct):
        restored = launch(dest, '', 1, 0)
        assert any('Resuming epoch 0 after 2/5 microbatches' in line for line in restored)
        assert not (dest/'mid-epoch.pt').exists()
    expected = trace(ref)
    assert [r['train'] for r in expected] == [True]*5+[False]*2
    counts = {}
    for label, actual, target in [('before_kill', prefix, expected[:4]),
                                  ('after_refusal', trace(origin)[len(prefix):], expected[2:]),
                                  ('direct_resume', trace(direct), expected[2:])]:
        counts[label] = {k:sum(x[k]!=y[k] for x,y in zip(actual,target,strict=True)) for k in target[0]}
    ckpt = read_ckpt(ref/'0.pt')
    sections = {dest.name:compare(ckpt,read_ckpt(dest/'0.pt')) for dest in (origin,direct)}
    csv_equal = all((dest/'results.csv').read_bytes()==(ref/'results.csv').read_bytes() for dest in (origin,direct))
    driver = BASE/'recipes/spatex_fixed4_full_20261202.sh'
    pin = [line.strip() for line in driver.read_text().splitlines() if 'PRA_NUM_THREADS=1' in line.split()]
    resolved = (renderer == dict(version=version('pyroomacoustics'), num_threads=1)
                and rejection['unchanged'] and rejection['existing_trace_unchanged'] and not rejection['epoch_checkpoint_exists']
                and not rejection['temp_exists'] and rejection['configuration_mismatch']
                and all(not any(d.values()) for d in counts.values())
                and all(not s['different_leaves'] for groups in sections.values() for s in groups.values()) and csv_equal)
    report = dict(resolved=resolved, mid_epoch_sha256=revision, cpu_affinity=sorted(os.sched_getaffinity(0)),
                  initial_boundary=initial, saved_room_renderer=renderer, launches=launches, changed_renderer=rejection,
                  same_renderer_trace_mismatches=counts, same_renderer_vs_uninterrupted_sections=sections,
                  csv_matches_uninterrupted=csv_equal, full_driver=dict(sha256=sha(driver.read_bytes()), explicit_pin_lines=pin),
                  thread_default_lookup_only=renderer_default())
    json_dump(HERE/'renderer.json', report)
    assert resolved and pin, 'See renderer.json for renderer recovery checks'


if __name__ == '__main__':
    if sys.argv[1:2] == ['child']:
        folder, start, fault, workers, limit, *threads = sys.argv[2:]
        train(Path(folder), int(start), fault, int(workers), limit, int(threads[0]) if threads else None)
    else:
        with tempfile.TemporaryDirectory(dir=HERE, prefix='.run-') as tmp:
            if sys.argv[1:] == ['--rir-probe']:
                renderer_probe(Path(tmp))
            elif not sys.argv[1:]:
                run(Path(tmp))
            else:
                raise SystemExit('Usage: verify.py [--rir-probe]')
