"""Stop the supplemental CPU run before it can consume DiCoW's RAM reserve."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

def available():
    line=next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
    return int(line.split()[1])*1024

if available()<23*2**30:
    sys.exit("Host needs 23 GiB available before starting the supplementary FP32 worker.")
p=subprocess.Popen(sys.argv[1:])
try:
    while p.poll() is None:
        if available()<12*2**30:
            p.terminate()
            sys.exit("Stopped supplementary worker to return memory to primary services.")
        time.sleep(1)
    sys.exit(p.returncode)
finally:
    if p.poll() is None:
        p.terminate()
        p.wait()
