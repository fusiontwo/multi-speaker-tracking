"""Pace bulk GGUF input in the dedicated overnight cgroup before inference starts."""
import ctypes
import datetime
import json
import mmap
import os
import signal
import time
import urllib.request
from pathlib import Path

MIB = 1024 * 1024
GIB = MIB * 1024

def group():
    entry = Path('/proc/self/cgroup').read_text().strip().split('::')[-1]
    if Path(entry).name != 'proposal-overnight-20261203-safe.service':
        return None
    return Path('/sys/fs/cgroup') / entry.lstrip('/')

def pressure():
    return float(Path('/proc/pressure/memory').read_text().splitlines()[1].split()[1].split('=')[1])

def receipt(log, **row):
    row['time'] = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    with log.open('a') as f:
        f.write(json.dumps(row) + '\n')

def prepare(path, log):
    cg = group()
    if not cg or path.stat().st_size < 10 * GIB:
        return None
    # Inspect residency without touching pages. Bring cold regions in gradually in
    # this same memory-limited group. Direct reclaim of another workload is excluded.
    started = time.monotonic()
    page = mmap.PAGESIZE
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
        base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        pages = (len(mm) + page - 1) // page
        vec = (ctypes.c_ubyte * pages)()
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.mincore(ctypes.c_void_p(base), ctypes.c_size_t(len(mm)), vec) != 0:
            raise OSError(ctypes.get_errno(), 'mincore')
        resident = bytes(vec)
        cold = sum(1 for x in resident if not x & 1)
        receipt(log, event='prewarm_start', cold_gib=round(cold*page/GIB, 3))
        step = 8*MIB
        read = 0
        soft = int((cg/'memory.high').read_text())
        for offset in range(0, len(mm), step):
            if all(resident[offset//page:(offset+step)//page]):
                continue
            if int((cg/'memory.current').read_text()) >= soft - 3*GIB:
                break
            while pressure() >= .5:
                time.sleep(1)
            if not os.pread(f.fileno(), step, offset):
                break
            read += step
            time.sleep(.055)
    while pressure() >= .18:
        time.sleep(1)
    receipt(log, event='prewarm_end', read_gib=round(read/GIB,3), seconds=round(time.monotonic()-started,2))
    return cg

def paced_load(proc, cg, log, url):
    """Only pace startup. The server runs continuously once it accepts health queries."""
    if cg is None:
        return
    start = time.monotonic()
    last_record = 0
    last_health = 0
    # The original runtime first maps weights, then materializes its own buffers.
    # Limit sudden page faults under pressure without increasing any resource limit.
    while proc.poll() is None:
        if time.monotonic()-last_record >= 5:
            raw = dict(line.split() for line in (cg/'memory.stat').read_text().splitlines())
            receipt(log, event='server_startup', anon_mib=int(raw['anon'])//MIB,
                    file_mib=int(raw['file'])//MIB, full_psi10=pressure())
            last_record = time.monotonic()
        if proc.poll() is not None or time.monotonic()-start>=560:
            break
        if time.monotonic()-last_health >= 1:
            last_health = time.monotonic()
            try:
                with urllib.request.urlopen(url+'/health', timeout=.15) as response:
                    if json.load(response)['status']=='ok':
                        break
            except (OSError, ValueError):
                pass
        proc.send_signal(signal.SIGSTOP)
        try:
            time.sleep(.50 if pressure()>=1 else .24)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGCONT)
        time.sleep(.025)
    receipt(log,event='normal_scheduling',seconds=round(time.monotonic()-start,2))
