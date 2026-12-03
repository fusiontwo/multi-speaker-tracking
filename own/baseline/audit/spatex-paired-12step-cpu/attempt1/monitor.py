"""External RSS guard plus the parent unit's kernel memory and runtime limits."""
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
cgroup = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
rss_cap = 6 * 1024**2  # KiB
limit = int((cgroup / 'memory.max').read_text())
assert limit == 5 * 1024**3 and int((cgroup/'memory.swap.max').read_text()) == 0
assert os.sched_getaffinity(0) == {0, 1, 2}
start = time.monotonic()
why = None
with (out/'run.log').open('a', buffering=1) as log:
    child = subprocess.Popen([sys.executable, '-IB', str(out/'run_long.py')], stdout=log, stderr=subprocess.STDOUT)
    while child.poll() is None:
        try:
            status = (Path('/proc')/str(child.pid)/'status').read_text()
        except FileNotFoundError:
            continue
        rss = [int(row.split()[1]) for row in status.splitlines() if row.startswith(('VmRSS:', 'VmHWM:'))]
        if max(rss, default=0) > rss_cap - 256*1024:
            why = 'RSS guard reached 5.75 GiB'
        if time.monotonic()-start >= 3590:
            why = 'wall time guard reached'
        if why:
            child.kill()
            break
        time.sleep(.05)
    code = child.wait()
peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
record = dict(child_exit=code, guard_trigger=why, elapsed_seconds=time.monotonic()-start, max_rss_kib=peak,
              rss_limit_kib=rss_cap, affinity=sorted(os.sched_getaffinity(0)), cgroup_memory_max_bytes=limit,
              cgroup_peak_bytes=int((cgroup/'memory.peak').read_text()), memory_events=(cgroup/'memory.events').read_text())
(out/'resources.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record), flush=True)
sys.exit(0 if code == 0 and why is None and peak <= rss_cap else 1)
