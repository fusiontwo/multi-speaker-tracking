"""Sample actual trainer, RIR worker and device counters during a continuation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def collect(pid, folder, output, end):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase_resume_when_available import stored_step

    initial = stored_step(folder / "resume.npz")
    group = os.getpgid(pid)
    with output.open("a") as out:
        while Path(f"/proc/{pid}").exists():
            step = max(
                (int(p.stem.split("-")[1]) for p in folder.glob("step-*.json")),
                default=initial,
            )
            procs = {}
            for path in Path("/proc").iterdir():
                if not path.name.isdigit():
                    continue
                try:
                    pg = os.getpgid(int(path.name))
                    if (
                        pg != group
                        and b"phase_crossed_cache.py"
                        not in Path(f"/proc/{pg}/cmdline").read_bytes()
                    ):
                        continue
                    cmd = (path / "cmdline").read_bytes()
                    if not any(
                        k in cmd
                        for k in (
                            b"phase_crossed_cache.py",
                            b"phase_continue_b512.py",
                            b"spawn_main",
                        )
                    ):
                        continue
                    stat = (path / "stat").read_text().split()
                    io = dict(
                        s.split(": ") for s in (path / "io").read_text().splitlines()
                    )
                    procs[path.name] = dict(
                        user_ticks=int(stat[13]),
                        system_ticks=int(stat[14]),
                        read_bytes=int(io["read_bytes"]),
                        write_bytes=int(io["write_bytes"]),
                        rss_pages=int(stat[23]),
                    )
                except (FileNotFoundError, PermissionError, ProcessLookupError):
                    continue
            gpu = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
            out.write(
                json.dumps(
                    dict(
                        epoch=time.time(),
                        step=step,
                        trainer_pid=pid,
                        clk_tck=os.sysconf("SC_CLK_TCK"),
                        gpu_util_mem=gpu,
                        processes=procs,
                    )
                )
                + "\n"
            )
            out.flush()
            if step >= end:
                break
            time.sleep(30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trainer_pid", type=int)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--until", type=int, required=True)
    a = p.parse_args()
    collect(a.trainer_pid, a.folder, a.output, a.until)
