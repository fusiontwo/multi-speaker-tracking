"""Unified-memory allocator for the Nemotron card runs: build, install hook, smoke test, monitored execution.

    python3 tools/nemo_managed.py build STACK      # compile tools/nemo_managed_alloc.c against the STACK's own CUDA runtime
    python3 tools/nemo_managed.py smoke STACK      # GPU: allocator really active, identical results, oversubscription works

The card's command (default max_batch_dur) needs more memory than this 16 GB GPU has: one batched torch.stft of the first
sub-batch holds the padded input, the windowed frames and the complex output at once, 15.7 to 15.8 GiB
(evidence/inputs/nemotron-card-stft-memory.json). The allocator gives blocks of at least 256 MiB from CUDA unified memory, which
the driver pages to host memory when the GPU is full. The official code runs unchanged; only where the bytes live changes.
SITECUSTOMIZE installs it before any CUDA allocation (NEMO_MANAGED_ALLOC=<.so>). At exit it writes memory statistics
(NEMO_MEMORY_STATS=<json>): the allocator's own call counters, which prove that PyTorch allocated through it, or PyTorch's
statistics for the default allocator. It can also import a tool's hook module (NEMO_HOOK_MAIN=<module>). Any failure ends the
process with exit code 97, because Python would otherwise only print a sitecustomize error and run the code unhooked.
run_monitored() runs a command in its own session and samples, every second: host MemAvailable, swap use, /proc/vmstat
(swap-ins/outs, major faults, page migrations), the resident memory of the job's processes, and the GPU's used memory and PCIe
traffic (nvidia-smi dmon). Unified-memory page migration travels over PCIe, so the PCIe totals bound it. It stops the job when
host memory or swap crosses a guard or the time limit passes, and records why.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
SOURCE = base/'tools/nemo_managed_alloc.c'
STAT_FIELDS = ('pool_current', 'pool_peak', 'managed_current', 'managed_peak', 'allocated_peak', 'managed_blocks', 'failed_allocations',
               'malloc_calls', 'free_calls', 'pool_blocks')
SITECUSTOMIZE = r'''import os, sys
try:
    import atexit, ctypes, json, resource
    MAIN = os.getpid()
    LIBRARY = os.environ.get('NEMO_MANAGED_ALLOC')
    import torch
    if LIBRARY:
        torch.cuda.memory.change_current_allocator(torch.cuda.memory.CUDAPluggableAllocator(LIBRARY, 'nm_malloc', 'nm_free'))
        NM = ctypes.CDLL(LIBRARY)
    FIELDS = %r

    def memory_stats():
        stats = dict(library=LIBRARY, host_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                     cuda_initialized=torch.cuda.is_initialized())
        if LIBRARY:
            out = (ctypes.c_size_t * len(FIELDS))()
            NM.nm_stats(out)
            counts = dict(zip(FIELDS, out))
            stats.update(allocator='unified memory for blocks >= 256 MiB, stream-ordered pool otherwise',
                         **{k: (v / 2**30 if k in ('pool_current', 'pool_peak', 'managed_current', 'managed_peak', 'allocated_peak') else int(v))
                            for k, v in counts.items()})
            stats['allocator_active'] = counts['malloc_calls'] > 0
        elif torch.cuda.is_initialized():
            stats.update(allocator='PyTorch caching allocator', allocated_peak=torch.cuda.max_memory_allocated() / 2**30,
                         reserved_peak=torch.cuda.max_memory_reserved() / 2**30,
                         allocation_count=int(torch.cuda.memory_stats().get('allocation.all.allocated', 0)))
            stats['allocator_active'] = stats['allocation_count'] > 0
        else:
            stats.update(allocator='PyTorch caching allocator', allocator_active=False)
        if torch.cuda.is_initialized():
            stats['total_gib'] = torch.cuda.get_device_properties(0).total_memory / 2**30
        return stats

    @atexit.register
    def _write_stats():
        if os.getpid() == MAIN and os.environ.get('NEMO_MEMORY_STATS'):
            with open(os.environ['NEMO_MEMORY_STATS'], 'w') as stream:
                json.dump(memory_stats(), stream, indent=1)

    if os.environ.get('NEMO_HOOK_MAIN'):
        __import__(os.environ['NEMO_HOOK_MAIN'])
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(97)
''' % (STAT_FIELDS,)
SMOKE = r'''
import os, sys, torch
torch.manual_seed(0)
x = torch.randn(2, 40_000_000, device='cuda')    # 0.30 GiB input; its STFT intermediates are unified-memory blocks under the allocator
spec = torch.stft(x, n_fft=512, hop_length=160, win_length=400, center=True, window=torch.hann_window(400, periodic=False, device='cuda'),
                  return_complex=True, pad_mode='constant')
mel = torch.matmul(torch.randn(128, 257, device='cuda'), spec.abs().pow(2))
small = torch.nn.functional.gelu(torch.randn(64, 1024, device='cuda', dtype=torch.bfloat16) @ torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16))
result = dict(stft=spec.cpu(), mel=mel.cpu(), small=small.cpu())
if sys.argv[2] == 'oversubscribe':  # more than the GPU's memory, touched by kernels: needs unified-memory paging
    del x, spec, mel
    total = torch.cuda.get_device_properties(0).total_memory
    blocks = [torch.ones(1 << 28, device='cuda') for _ in range(int(1.15 * total) // (1 << 30) + 1)]   # 1 GiB each
    result['oversubscribed_gib'] = len(blocks)
    result['oversubscribed_sum'] = float(sum(float(b.sum(dtype=torch.float64)) for b in blocks))
torch.save(result, sys.argv[1])
'''


def library(stack):
    """Path of the compiled allocator for STACK (rebuilt when the source changes)."""
    site = next((root/f'env/nemotron-official-{stack}/lib').glob('python3*/site-packages'))
    runtime = next(site.glob('nvidia/*/lib/libcudart.so.*'))
    digest = hashlib.sha256(SOURCE.read_bytes() + str(runtime).encode()).hexdigest()[:16]
    target = root/'build'/f'nemo-managed-{stack}-{digest}.so'
    if not target.is_file():
        target.parent.mkdir(exist_ok=True)
        subprocess.run(['gcc', '-O2', '-Wall', '-shared', '-fPIC', '-o', str(target), str(SOURCE), f'-L{runtime.parent}',
                        f'-l:{runtime.name}', f'-Wl,-rpath,{runtime.parent}'], check=True)
    return target


def install(folder):
    """Write the hook folder used with PYTHONPATH=<folder>."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'sitecustomize.py').write_text(SITECUSTOMIZE)
    return folder


def _meminfo():
    info = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        info[key] = int(value.split()[0]) * 1024
    return info


def _vmstat():
    keep = ('pswpin', 'pswpout', 'pgmajfault', 'pgmigrate_success', 'pgmigrate_fail', 'numa_pages_migrated')
    return {k: int(v) for k, v in (line.split() for line in Path('/proc/vmstat').read_text().splitlines()) if k in keep}


def _session_rss(sid):
    total = 0
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[3]) != sid:  # field 6 of /proc/<pid>/stat: session id
                continue
            for line in (entry/'status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    total += int(line.split()[1]) * 1024
        except (OSError, IndexError, ValueError):
            continue
    return total


def run_monitored(argv, cwd, env, log_path, time_limit_s, min_available_gib=6.0, max_swap_growth_gib=1.0):
    """Run ARGV in its own session under the resource guards; return the exit code and the measurements."""
    start_mem, start_vm = _meminfo(), _vmstat()
    swap_start = start_mem['SwapTotal'] - start_mem['SwapFree']
    with open(log_path, 'a') as log:
        job = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    dmon = subprocess.Popen(['nvidia-smi', 'dmon', '-s', 'mt', '-d', '1'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    os.set_blocking(dmon.stdout.fileno(), False)
    began, stopped, samples = time.time(), None, dict(min_available=start_mem['MemAvailable'], max_swap_growth=0, max_rss=0,
                                                       fb_max_mib=0, pcie_rx_mib=0.0, pcie_tx_mib=0.0, dmon_rows=0)
    buffer = ''
    while job.poll() is None:
        time.sleep(1)
        mem = _meminfo()
        samples['min_available'] = min(samples['min_available'], mem['MemAvailable'])
        growth = mem['SwapTotal'] - mem['SwapFree'] - swap_start
        samples['max_swap_growth'] = max(samples['max_swap_growth'], growth)
        samples['max_rss'] = max(samples['max_rss'], _session_rss(job.pid))
        try:
            buffer += dmon.stdout.read() or ''
        except (OSError, TypeError):
            pass
        *lines, buffer = buffer.split('\n')
        for line in lines:
            parts = line.split()
            if len(parts) == 6 and parts[0].isdigit():  # columns: gpu fb bar1 ccpm rxpci txpci (MB, MB, MB, MB/s, MB/s)
                samples['fb_max_mib'] = max(samples['fb_max_mib'], int(parts[1]))
                samples['pcie_rx_mib'] += float(parts[4]) if parts[4] != '-' else 0
                samples['pcie_tx_mib'] += float(parts[5]) if parts[5] != '-' else 0
                samples['dmon_rows'] += 1
        reason = None
        if mem['MemAvailable'] < min_available_gib * 2**30:
            reason = f'host MemAvailable {mem["MemAvailable"] / 2**30:.2f} GiB below the {min_available_gib} GiB guard'
        elif growth > max_swap_growth_gib * 2**30:
            reason = f'swap use grew by {growth / 2**30:.2f} GiB, above the {max_swap_growth_gib} GiB guard'
        elif time.time() - began > time_limit_s:
            reason = f'time limit {time_limit_s:.0f} s exceeded'
        if reason and stopped is None:
            stopped = reason
            os.killpg(job.pid, signal.SIGTERM)
            try:
                job.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(job.pid, signal.SIGKILL)
    dmon.terminate()
    dmon.wait()
    end_vm = _vmstat()
    return dict(exit_code=job.returncode, wall_s=round(time.time() - began, 1), stopped_by_guard=stopped,
                host_min_available_gib=round(samples['min_available'] / 2**30, 2), swap_growth_max_gib=round(samples['max_swap_growth'] / 2**30, 3),
                job_rss_max_gib=round(samples['max_rss'] / 2**30, 2), gpu_used_max_mib=samples['fb_max_mib'],
                pcie_rx_gib=round(samples['pcie_rx_mib'] / 1024, 2), pcie_tx_gib=round(samples['pcie_tx_mib'] / 1024, 2),
                dmon_seconds=samples['dmon_rows'], vmstat_delta={k: end_vm[k] - start_vm.get(k, 0) for k in end_vm},
                guards=dict(min_available_gib=min_available_gib, max_swap_growth_gib=max_swap_growth_gib, time_limit_s=time_limit_s))


def smoke(stack):
    python = root/f'env/nemotron-official-{stack}/bin/python'
    work = root/'outputs'/f'nemo-managed-smoke-{stack}'
    hook = install(work/'hook')
    env = dict(os.environ, PYTHONPATH=str(hook), OMP_NUM_THREADS='1')
    env.pop('NEMO_MANAGED_ALLOC', None)
    runs = {}
    for name, extra, mode in (('default', {}, 'plain'), ('managed', {'NEMO_MANAGED_ALLOC': str(library(stack))}, 'plain'),
                              ('oversubscribed', {'NEMO_MANAGED_ALLOC': str(library(stack))}, 'oversubscribe')):
        for stale in (work/f'{name}.pt', work/f'{name}.json'):
            stale.unlink(missing_ok=True)
        measured = run_monitored([str(python), '-c', SMOKE, str(work/f'{name}.pt'), mode], work,
                                 dict(env, **extra, NEMO_MEMORY_STATS=str(work/f'{name}.json')), work/f'{name}.log', time_limit_s=900)
        runs[name] = dict(measured, memory=json.loads((work/f'{name}.json').read_bytes()) if (work/f'{name}.json').is_file() else None)
    compare = r'''
import json, sys, torch
a, b, c = (torch.load(p) for p in sys.argv[1:4])
out = {}
for k in ('stft', 'mel', 'small'):
    out[k] = dict(shape=list(a[k].shape), dtype=str(a[k].dtype), same_shape_dtype=all(x[k].shape == a[k].shape and x[k].dtype == a[k].dtype for x in (b, c)),
                  bitwise=bool(torch.equal(a[k], b[k]) and torch.equal(a[k], c[k])), finite=bool(torch.isfinite(a[k]).all()))
out['oversubscribed_gib'] = c.get('oversubscribed_gib')
out['oversubscribed_sum_exact'] = c.get('oversubscribed_sum') == float(c.get('oversubscribed_gib', 0) * (1 << 28))
print(json.dumps(out))
'''
    ok = all(r['exit_code'] == 0 and r['memory'] for r in runs.values())
    check = json.loads(subprocess.check_output([str(python), '-c', compare, *(str(work/f'{n}.pt') for n in runs)], text=True)) if ok else {}
    total = runs['default']['memory'].get('total_gib', 0) if ok else 0
    activation = dict(
        default_uses_pytorch_allocator=ok and runs['default']['memory']['library'] is None and runs['default']['memory']['allocator_active'],
        managed_uses_shim=ok and runs['managed']['memory']['allocator_active'] and runs['managed']['memory']['managed_blocks'] > 0,
        oversubscribed_beyond_gpu=ok and runs['oversubscribed']['memory']['managed_peak'] > total > 0)
    result = dict(stack=stack, library=str(library(stack)), library_sha256=hashlib.sha256(library(stack).read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), runs=runs, bitwise=check, activation=activation,
                  passed=bool(ok and all(check[k]['bitwise'] and check[k]['same_shape_dtype'] and check[k]['finite'] for k in ('stft', 'mel', 'small'))
                              and check['oversubscribed_sum_exact'] and all(activation.values())))
    (base/'evidence/inputs'/f'nemotron-managed-allocator-smoke-{stack}.json').write_text(json.dumps(result, indent=1)+'\n')
    print(stack, 'smoke', 'PASSED' if result['passed'] else 'FAILED', activation, {k: v.get('bitwise') for k, v in check.items() if isinstance(v, dict)},
          {k: (v['exit_code'], v['stopped_by_guard'], v['wall_s']) for k, v in runs.items()}, flush=True)
    return result['passed']


if __name__ == '__main__':
    action, stack = sys.argv[1:3]
    if action == 'build':
        print(library(stack))
    elif action == 'smoke':
        sys.exit(0 if smoke(stack) else 1)
