"""Calculate end-to-end segment speeds and CPU/disk activity from actual training receipts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def run(folder):
    scratch = folder / "scratch"
    reports = [json.loads(p.read_text()) for p in scratch.glob("step-*.json")]
    reports.sort(key=lambda r: r["step"])
    by_step = {r["step"]: r for r in reports}
    groups = {}
    for label, first, last in (
        ("pilot", 0, 256),
        ("continued", 256, 2048),
        ("wider_replay", 2048, 2560),
    ):
        slab = [r for r in reports if first < r["step"] <= last]
        elapsed = by_step[last]["training_session_s"] - (
            by_step[first]["training_session_s"] if first else 0
        )
        stats = {
            k: sum(r[k] for r in slab)
            for k in (
                "update_s",
                "cold_wait_s",
                "cache_fill_s",
                "host_wait_s",
                "grad_and_h2d_s",
                "optimizer_s",
                "checkpoint_s",
            )
        }
        groups[label] = dict(
            first=first,
            last=last,
            elapsed_s=elapsed,
            samples_s=(last - first) * 512 / elapsed,
            seconds=stats,
            peak_allocator_bytes=max(r["peak_device_bytes"] for r in slab),
        )
    blocks = [json.loads(p.read_text()) for p in scratch.glob("block-*.json")]
    inputs = {
        key: sum(b.get(key, 0) for b in blocks)
        for key in ("read_or_generate_s", "crop_s", "render_stft_h2d_return_s")
    }
    with (scratch / "gpu-series.csv").open() as f:
        trace = list(csv.reader(f))[1:]
    util = np.array([int(r[1].split()[0]) for r in trace])
    host = json.loads((folder / "host-profile.json").read_text())
    workers = [p for p in host["processes"].values() if p["role"] == "simulator"]
    busy = sum(p["cpu_seconds"] for p in workers) / (
        len(workers) * host["sampled_wall_s"]
    )
    # Cold-only block transitions, excluding initialization, sleep and pure warm hits.
    # update_s and wait are serial on the trainer; CPU generation partly overlaps update_s.
    durations = []
    previous = 256
    for r in reports:
        stop = r["step"]
        if stop <= 256:
            continue
        if stop > 2048:
            break
        if r["cold_wait_s"] >= 1:
            durations.append(
                (
                    stop - previous,
                    r["update_s"]
                    + r["cold_wait_s"]
                    + r["cache_fill_s"]
                    + r["checkpoint_s"],
                )
            )
        previous = stop
    counted = int(sum(n for n, t in durations))
    cold = sum(t for n, t in durations)
    return dict(
        segments=groups,
        first_materialization_component_s=inputs,
        first_materialization_origins={
            o: sum(b["origin"] == o for b in blocks)
            for o in {b["origin"] for b in blocks}
        },
        device_samples=len(util),
        mean_gpu_util_percent=util.mean(),
        fraction_samples_util_below_10_percent=float(np.mean(util < 10)),
        sampled_worker_wall_s=host["sampled_wall_s"],
        worker_core_utilization_fraction=busy,
        cold_wait_blocks=dict(
            n=len(durations),
            updates=counted,
            samples_s=counted * 512 / cold if cold else None,
            projected_clean_gpu_h_at_these_boundaries=670000 * cold / (3600 * counted)
            if counted
            else None,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.folder), indent=2) + "\n")
