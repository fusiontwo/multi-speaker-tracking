#!/usr/bin/env bash
# Read-only snapshot of the host memory settings and state (user "Execution Continuation & System Maintenance Approval" §2: record
# swappiness, MemAvailable, swap use, memory pressure and the GPU state before and after the Nemotron root action).
#   bash recipes/host_state_20261129.sh LABEL   ->  evidence/inputs/host-memory-state-<YYYYmmdd-HHMMSS>-LABEL.json
set -u
base=$(cd "$(dirname "$0")/.." && pwd -P)
out=$base/evidence/inputs/host-memory-state-$(date +%Y%m%d-%H%M%S)-$1.json
gpu=$(timeout 10 nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks_event_reasons.active --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
pids=$(timeout 10 nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | tr '\n' ';')
python3 - "$out" "$gpu" "$pids" <<'EOF'
import json, subprocess, sys, time
from pathlib import Path
out, gpu, pids = sys.argv[1:4]
read = lambda p: Path(p).read_text().strip()
sysctl = {k: read(f'/proc/sys/vm/{k}') for k in ('swappiness', 'vfs_cache_pressure', 'min_free_kbytes', 'watermark_scale_factor',
          'watermark_boost_factor', 'compaction_proactiveness', 'extfrag_threshold', 'zone_reclaim_mode', 'overcommit_memory',
          'panic_on_oom', 'page-cluster', 'dirty_ratio', 'dirty_background_ratio') if Path(f'/proc/sys/vm/{k}').exists()}
mem = {l.split(':')[0]: int(l.split()[1]) for l in read('/proc/meminfo').splitlines()}
vm = {l.split()[0]: int(l.split()[1]) for l in read('/proc/vmstat').splitlines()}
keep = ('pswpin', 'pswpout', 'pgmajfault', 'compact_stall', 'compact_fail', 'compact_success', 'pgmigrate_success', 'pgmigrate_fail',
        'pgscan_direct', 'pgsteal_direct', 'pgscan_kswapd', 'pgsteal_kswapd', 'allocstall_dma32', 'allocstall_normal', 'oom_kill')
g = gpu.split(',') if gpu else []
result = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), label=Path(out).stem.split('-', 4)[-1], sysctl_vm=sysctl,
              transparent_hugepage=dict(enabled=read('/sys/kernel/mm/transparent_hugepage/enabled'),
                                        defrag=read('/sys/kernel/mm/transparent_hugepage/defrag')),
              swaps=read('/proc/swaps').splitlines(),
              meminfo_gib={k: round(mem[k] / 2**20, 3) for k in ('MemTotal', 'MemFree', 'MemAvailable', 'Cached', 'Shmem', 'AnonPages',
                                                                  'SwapTotal', 'SwapFree', 'SwapCached', 'Dirty') if k in mem},
              swap_used_gib=round((mem['SwapTotal'] - mem['SwapFree']) / 2**20, 3),
              pressure=dict(memory=read('/proc/pressure/memory').splitlines(), io=read('/proc/pressure/io').splitlines()),
              buddyinfo=read('/proc/buddyinfo').splitlines(), vmstat={k: vm[k] for k in keep if k in vm},
              tmpfs_df=subprocess.run(['df', '-B1', '--output=target,used,avail', '/dev/shm', '/run/user/1000'], capture_output=True, text=True).stdout.splitlines(),
              gpu=dict(zip(('util_percent', 'memory_used_mib', 'memory_total_mib', 'temp_c', 'power_w', 'clock_event_reasons'), g)),
              gpu_compute_apps=[p for p in pids.split(';') if p])
Path(out).write_text(json.dumps(result, indent=1) + '\n')
print(out)
print('swappiness', sysctl['swappiness'], '| MemAvailable', result['meminfo_gib']['MemAvailable'], 'GiB | swap used', result['swap_used_gib'],
      'GiB | PSI memory', result['pressure']['memory'][0], '| GPU', g)
EOF
