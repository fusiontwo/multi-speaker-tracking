"""Pre-test memory gate for the one Nemotron smoke-test attempt (user messages of about 18:50 and 19:30, 2026-11-29; PROTOCOL.md
registration of 19:33). Read-only: changes no setting. Exit 0 only if every check holds right before the test; otherwise the
test is not run and Nemotron stays BLOCKED (resource). SwapFree >= 3 GiB is necessary, not sufficient, so all of these must hold:
  settings      vm.swappiness == 1 (the user's change); overcommit_memory and panic_on_oom recorded, never changed
  swap          SwapFree >= 3 GiB (3x the unchanged 1 GiB swap-growth guard)
  RAM           MemAvailable >= 30 GiB (worst-case host demand of the smoke test ~21.5 GiB: 19 x 1 GiB managed blocks + ~2.5 GiB
                RSS, plus the 6 GiB guard)
  commit        Committed_AS <= CommitLimit
  pressure      memory PSI some avg10 <= 1.00 and full avg10 <= 0.10
  kernel        since boot no OOM kill, page allocation failure, Xid, panic/BUG/Oops, hung task, and no NVRM line other than the two
                known warning lines of 16:54:54 (big-page fault-buffer fallback)
  GPU           no compute process on the GPU
Writes evidence/inputs/nemotron-memory-gate-<time>.json.
"""
import json
from pathlib import Path
import re
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
read = lambda p: Path(p).read_text().strip()
mem = {l.split(':')[0]: int(l.split()[1]) * 1024 for l in read('/proc/meminfo').splitlines()}
gib = lambda b: round(b / 2**30, 3)
psi = {}
for line in read('/proc/pressure/memory').splitlines():
    kind, *fields = line.split()
    psi[kind] = {k: float(v) for k, v in (f.split('=') for f in fields)}
kernel = subprocess.run(['journalctl', '-k', '-b', '--no-pager', '-q', '-o', 'short-iso'], capture_output=True, text=True).stdout.splitlines()
bad = re.compile(r'oom-kill|out of memory: kill|invoked oom-killer|page allocation failure|NVRM: Xid|kernel panic|\bbug:|oops|hung_task|blocked for more than', re.I)
known = ('nvCheckOkFailedNoLog: Check failed: Out of memory [NV_ERR_NO_MEMORY] (0x00000051) returned from _memdescAllocInternal',
         '_kgmmuClientShadowFaultBufferPagesAllocate: Allocation failed with big page size, retrying with default page size')
nvrm_other = [l for l in kernel if 'NVRM' in l and not any(k in l for k in known) and 'loading NVIDIA UNIX' not in l]
bad_lines = [l for l in kernel if bad.search(l) and not any(k in l for k in known)]
apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True).stdout.split('\n')
apps = [a for a in apps if a.strip()]
values = dict(swappiness=int(read('/proc/sys/vm/swappiness')), overcommit_memory=int(read('/proc/sys/vm/overcommit_memory')),
              panic_on_oom=int(read('/proc/sys/vm/panic_on_oom')), SwapFree_gib=gib(mem['SwapFree']), MemAvailable_gib=gib(mem['MemAvailable']),
              Committed_AS_gib=gib(mem['Committed_AS']), CommitLimit_gib=gib(mem['CommitLimit']), Shmem_gib=gib(mem['Shmem']),
              AnonPages_gib=gib(mem['AnonPages']), psi_memory=psi, kernel_bad_lines=bad_lines[-10:], kernel_nvrm_other=nvrm_other[-10:],
              gpu_compute_apps=apps)
checks = dict(swappiness_is_1=values['swappiness'] == 1, swapfree_ge_3gib=mem['SwapFree'] >= 3 * 2**30,
              memavailable_ge_30gib=mem['MemAvailable'] >= 30 * 2**30, committed_le_limit=mem['Committed_AS'] <= mem['CommitLimit'],
              psi_some_avg10_le_1=psi['some']['avg10'] <= 1.0, psi_full_avg10_le_0_1=psi['full']['avg10'] <= 0.1,
              kernel_clean=not bad_lines and not nvrm_other, gpu_idle=not apps)
record = dict(time=time.strftime('%F %T'), values=values, checks=checks, passed=all(checks.values()))
out = base/'evidence/inputs'/f"nemotron-memory-gate-{time.strftime('%Y%m%d-%H%M%S')}.json"
out.write_text(json.dumps(record, indent=1) + '\n')
print('memory gate', 'PASSED' if record['passed'] else 'FAILED', {k: v for k, v in checks.items() if not v} or '', out, flush=True)
sys.exit(0 if record['passed'] else 1)
