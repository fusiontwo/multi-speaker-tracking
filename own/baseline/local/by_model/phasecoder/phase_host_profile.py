"""Sample Linux scheduler, CPU and disk counters during an actual RIR worker pool run."""

import argparse
import json
import os
from pathlib import Path
import time


def counters(pid):
    path = Path("/proc", str(pid))
    fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
    io = dict(line.split(": ") for line in (path / "io").read_text().splitlines())
    # schedstat is per thread. CPU ticks in /proc/PID/stat cover the process.
    runnable_wait = 0
    for thread in (path / "task").iterdir():
        try:
            runnable_wait += int((thread / "schedstat").read_text().split()[1])
        except FileNotFoundError:
            continue
    return (
        int(fields[11]) + int(fields[12]),
        int(io["read_bytes"]),
        int(io["write_bytes"]),
        int(io["rchar"]),
        int(io["wchar"]),
        runnable_wait,
    )


def run(pid, output):
    children = set()
    for entry in Path("/proc", str(pid), "task").glob("*/children"):
        try:
            children.update(entry.read_text().split())
        except FileNotFoundError:
            continue
    workers = [
        int(i)
        for i in children
        if b"spawn_main" in Path("/proc", i, "cmdline").read_bytes()
    ]
    if len(workers) != 4:
        raise ValueError(f"Expected the four active simulation workers, got {workers}")
    pids = [pid, *workers]
    started = time.monotonic()
    first = {i: counters(i) for i in pids}
    last = first.copy()
    elapsed = 0
    while True:
        try:
            sample = {i: counters(i) for i in pids}
        except (FileNotFoundError, ProcessLookupError):
            break
        last = sample
        elapsed = time.monotonic() - started
        time.sleep(1)
    result = {}
    for i in pids:
        ticks, read, write, rchar, wchar, wait = (
            b - a for a, b in zip(first[i], last[i])
        )
        result[str(i)] = dict(
            role="trainer" if i == pid else "simulator",
            cpu_seconds=ticks / os.sysconf("SC_CLK_TCK"),
            logical_read_bytes=rchar,
            logical_write_bytes=wchar,
            disk_read_bytes=read,
            disk_write_bytes=write,
            runnable_wait_thread_seconds=wait / 1e9,
        )
    output.write_text(
        json.dumps(dict(sampled_wall_s=elapsed, processes=result), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pid", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.pid, args.output)
