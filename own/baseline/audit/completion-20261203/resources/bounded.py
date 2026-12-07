"""Run a resumable baseline worker in its own user cgroup under the post-boot limits."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import runpy
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
guard = runpy.run_path(str(HERE.parent / 'dicow/recovery/boot_guard.py'))
GIB = 2**30


def event(name, **data):
    row = dict(at=time.time(), name=name, **data)
    print(json.dumps(row), flush=True)
    with (HERE / 'bounded-events.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def gpu_idle():
    return not guard['foreign_cuda']()


def run(args):
    if not 0 < args.high < args.limit or not 0 < args.stop < args.limit:
        raise ValueError('invalid cgroup limits')
    unit = os.environ.get('BASELINE_WORKER_UNIT', 'baseline-' + args.name + '-1204')
    if (unit + '.service') not in Path('/proc/self/cgroup').read_text():
        raise RuntimeError('start in the corresponding systemd service with KillMode=control-group')
    group = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    unit_limit = args.limit if args.existing_unit_limit is None else args.existing_unit_limit
    assert 0 < unit_limit <= args.limit
    assert int((group/'memory.max').read_text()) == unit_limit*GIB
    assert int((group/'memory.high').read_text()) == args.high*GIB
    assert int((group/'memory.swap.max').read_text()) == 0
    def dependencies_ready():
        return all(p.exists() for p in args.after) and all(
            not asset.is_file() or result.is_file() for asset, result in args.after_if_available)

    while not dependencies_ready():
        time.sleep(10)
    lease=None
    if args.gpu:
        lease=(HERE/'active-gpu.lock').open('a')
    elif args.name in ('c1','c2','diarizen','gemma-modality','gemma-padding','gemma-diverse','acceptance','fixed-native-cpu','gemma-counter-inputs','fixed-shared-objective','community-vbx','gemma-fixed-decoder'):
        lease=(HERE/'large-model-cpu.lock').open('a')
    cmd = args.command
    if cmd and cmd[0] == '--':
        cmd = cmd[1:]
    assert cmd
    def ready(state):
        if not dependencies_ready() or not guard['allow'](state) or state['available'] < args.start_ram*GIB:
            return False
        if args.name=='c2' and state['available']>=46*GIB:
            first=group.parent/'baseline-dec05-c1.service'/'cgroup.procs'
            try:
                if first.read_text().strip():
                    return False
            except FileNotFoundError:
                pass
        if args.after_or_foreign_cuda and not args.after_or_foreign_cuda.is_file():
            worker=guard['props']().get('ControlGroup','')
            others=guard['foreign_cuda'](worker)
            if not others or not all(isinstance(pid,int) for pid in others):
                return False
        return not args.gpu or gpu_idle()

    # Observe the same host concurrently. Only check-and-launch needs the shared lock.
    # Holding it throughout the observation lets a CPU waiter consume the only idle GPU window.
    since=None
    with (HERE/'admission.lock').open('a') as lock:
        while True:
            state=guard['host']()
            if not ready(state):
                since=None
            elif since is None:
                since=time.monotonic()
            elif time.monotonic()-since >= 20:
                fcntl.flock(lock,fcntl.LOCK_EX)
                try:
                    state=guard['host']()
                    if not ready(state):
                        since=None
                    else:
                        if lease:
                            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        child=subprocess.Popen(cmd,cwd=ROOT)
                        event(args.name,event='start',pid=child.pid,host=state,cmd=cmd)
                        break
                except BlockingIOError:
                    pass
                finally:
                    fcntl.flock(lock,fcntl.LOCK_UN)
            time.sleep(1)
    while child.poll() is None:
        state = guard['host']()
        used = int((group/'memory.current').read_text())
        owner='/'+str(group.relative_to('/sys/fs/cgroup'))
        other=guard['foreign_cuda'](owner) if args.gpu else []
        strict_pressure = args.name in ('c1','c2','c2score') or os.environ.get('BASELINE_SINGLE_WINDOW')=='1'
        pressure_stop = strict_pressure and state['full_psi10'] >= 0.1
        disk_floor = unit.startswith('baseline-dec05-') and state['disk_free'] < 43_500_000_000
        if pressure_stop or disk_floor or guard['danger'](state) or used > args.stop*GIB or state['available'] <= args.floor*GIB or other:
            event(args.name, event='guard-stop', host=state, foreign_cuda=other, memory=used, peak=int((group/'memory.peak').read_text()))
            # systemd kills every remaining child even if the worker created a separate session.
            return 75
        time.sleep(0.8)
    event(args.name, event='exit', rc=child.returncode, host=guard['host'](), peak=int((group/'memory.peak').read_text()),
          memory_events=(group/'memory.events').read_text())
    return child.returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--high', type=int, required=True)
    parser.add_argument('--limit', type=int, required=True)
    parser.add_argument('--existing-unit-limit', type=int, help='Retain the lower MemoryMax of an existing registered service')
    parser.add_argument('--stop', type=float, required=True)
    parser.add_argument('--start-ram', type=float, default=36)
    parser.add_argument('--floor', type=float, default=24)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--after-or-foreign-cuda', type=Path)
    parser.add_argument('--after-if-available',type=Path,nargs=2,action='append',default=[],metavar=('ASSET','RESULT'))
    parser.add_argument('--after', type=Path, action='append', default=[])
    import sys
    pos = sys.argv.index('--')
    args = parser.parse_args(sys.argv[1:pos])
    args.command = sys.argv[pos+1:]
    raise SystemExit(run(args))
