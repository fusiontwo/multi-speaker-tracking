"""Recover only the interrupted B decoder using the previously validated native token cache."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'audit/dicow-direct-20261203'))
import batch
import direct as d

OUT = d.ROOT / 'outputs/dicow-nsf-b-token-recovery'
CACHE = OUT / 'tokens'
WRAPPER = ROOT / 'recipes/dicow_batch_checkpoints.py'
JOURNAL = OUT / 'events.jsonl'


def run():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    group = batch.memory_group()
    assert 0 < batch.cgroup_value(group, 'memory.max') <= batch.CAP
    assert batch.cgroup_value(group, 'memory.swap.max') == 0
    pilot = batch.read(ROOT / 'evidence/inputs/dicow-batch-checkpoint-pilot.json')
    assert d.sha(WRAPPER) == pilot['wrapper_sha256']
    ref, pairs, inputs = d.roster('nsf')
    install = d.install('b')
    masks = d.WORK / 'b/nsf/segments-1'
    ident = batch.identity('nsf', 'b', inputs, install[0])
    models = d.check_models()
    driver_models = d.check_models(True)
    batch.verify(masks, 'segments', ident, ref, pairs, None, driver_models, install)
    cmd = d.commands(install, ref, masks)['diar']
    actual = [cmd[0], str(WRAPPER), *cmd[1:]]
    budget = batch.disk_budget('nsf', 'diar', batch.read(Path(batch.__file__).with_name('resources.json')))
    budget['cache'] = 256 * batch.MiB
    latest = None
    while not (OUT / 'completed.json').exists():
        try:
            with ExitStack() as locks:
                for name in ('large-gpu.lock', 'dicow-second-gpu.lock'):
                    handle = locks.enter_context((d.ROOT / name).open('rb'))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                ram = batch.available_ram()
                free = shutil.disk_usage(OUT).free
                batch.budget_check(free, ram, budget, 'diar')
                gpu = batch.gpu_info(0, clients=True)
                batch.check_gpu(gpu, 'diar')
                work = Path(tempfile.mkdtemp(prefix='decode-', dir=OUT))
                env = d.environment(install[0], 'b', work)
                env.update(CUDA_VISIBLE_DEVICES=gpu['uuid'], DICOW_BATCH_CHECKPOINTS=str(CACHE))
                runtime = batch.runtime_cuda(install[1], env)
                runtime.update(weights=pilot['checkpoint_revision'], source=str(install[0]), python=cmd[0],
                               gpu_uuid=gpu['uuid'], mask_sha256=d.sha(masks/ref.name), commit=d.COMMIT,
                               recovery_sha256=d.sha(__file__), direct_sha256=d.sha(d.__file__),
                               sealed_registration=d.sha(HERE/'registration.md'), inputs=inputs)
                d.write(work/'runtime.json', runtime)
                d.write(work/'command.json', actual)
                stats = dict(process_seconds=0.,gpu_process_hours=0.,board_util_hours_estimate=0.,
                             peak_sampled_board_mib=gpu['used_mib'],peak_sampled_cgroup_bytes=0,
                             min_available_ram_bytes=ram,min_disk_free_bytes=free)
                batch.emit(JOURNAL,dict(status='started',work=str(work),runtime=runtime))
                try:
                    with batch.worker_scratch(work) as scratch:
                        env['TMPDIR'] = scratch
                        batch.run_child(actual,env,work,'decode',group,0,gpu,stats)
                except RuntimeError as exc:
                    d.write(work/'failure.json',dict(reason=str(exc)))
                    if not str(exc).startswith('live host resource floor reached'):
                        raise
                    stored = len(list(CACHE.glob('[0-9]*.json')))
                    batch.emit(JOURNAL,dict(status='resource_interruption',stored=stored,work=str(work)))
                    if latest == stored:
                        raise RuntimeError('Repeated resource interruption at identical verified progress') from exc
                    latest = stored
                else:
                    rows = [json.loads(s) for s in (work/'batch-origins.jsonl').read_text().splitlines()]
                    assert len(rows)==389 and [r['batch'] for r in rows]==list(range(389))
                    for row in rows:
                        receipt = CACHE / f"{row['batch']:05d}.json"
                        assert d.sha(receipt)==row['receipt_sha256']
                        assert d.sha(receipt.with_suffix('.npz'))==batch.read(receipt)['sha256']
                    batch.verify(masks,'segments',ident,ref,pairs,None,driver_models,install)
                    result = dict(**d.score(work/'decode.log',work,pairs),work=str(work),native_command=cmd,
                                  executed_command=actual, wrapper_sha256=d.sha(WRAPPER), recovery_sha256=d.sha(__file__),
                                  cache_identity_sha256=d.sha(CACHE/'identity.json'), models=models,
                                  driver_sha256=d.sha(masks/'result.json'), mask_sha256=d.sha(masks/ref.name), **ident)
                    d.write(work/'complete.json',result)
                    d.write(OUT/'completed.pending',result)
                    (OUT/'completed.pending').replace(OUT/'completed.json')
                finally:
                    d.write(work/'telemetry.json',stats)
        except (BlockingIOError, batch.Deferred):
            pass
        if not (OUT/'completed.json').exists():
            time.sleep(30)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with (OUT/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
