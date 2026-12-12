"""Measure shared-board energy and CPU core time of the active crossed RIR producer."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def measure(r, pg, until, output):
    assert os.getpgid(pg) == pg
    ids = [
        int(p)
        for p in subprocess.check_output(
            ["ps", "-o", "pid=", "-g", str(pg)], text=True
        ).split()
    ]
    counter = {}
    rows = []
    while True:
        for p in ids:
            try:
                s = (Path("/proc") / str(p) / "stat").read_text().split()
                if int(s[4]) == pg:
                    counter[p] = int(s[13]) + int(s[14])
            except FileNotFoundError:
                pass
        step = max(int(f.stem[5:]) for f in (r / "crossed").glob("step-*.json"))
        reading = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        watts, util, mem = map(float, reading.split(","))
        rows.append(
            dict(
                epoch=time.time(),
                step=step,
                board_watts=watts,
                shared_util_pct=util,
                used_mib=mem,
            )
        )
        if step >= until:
            break
        time.sleep(10)
    cpu = sum(counter.values()) / os.sysconf("SC_CLK_TCK")
    seconds = rows[-1]["epoch"] - rows[0]["epoch"]
    wh = sum(
        (b["epoch"] - a["epoch"]) * (b["board_watts"] + a["board_watts"]) / 7200
        for a, b in zip(rows, rows[1:])
    )
    blocks = sum(
        x.split(" ", 1)[0].isdigit()
        for x in (r / "crossed-cache-pipelined.log").read_text().splitlines()
    )
    j = dict(
        producer_group=pg,
        observed_cpu_ticks=counter,
        clock_ticks_s=os.sysconf("SC_CLK_TCK"),
        observed_cpu_core_s=cpu,
        packed_blocks=blocks,
        packed_rirs=64 * blocks,
        core_seconds_per_packed_rir=cpu / (64 * blocks),
        estimated_cpu_core_h_for_one_complete_population=cpu
        / (64 * blocks)
        * 1500000
        / 3600,
        observed_steps=[rows[0]["step"], rows[-1]["step"]],
        shared_board_wh=wh,
        shared_board_mean_w=3600 * wh / seconds,
        rows=rows,
    )
    output.write_text(json.dumps(j, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("producer_process_group", type=int)
    parser.add_argument("until", type=int)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    measure(a.run, a.producer_process_group, a.until, a.output)
