"""Summarize nonoverlapping wall time and nested instrumentation from actual clean training."""

import argparse
import ast
from collections import Counter
import json
import math
import subprocess
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def stage(folder, start, end, parent):
    receipts = sorted(
        (
            read(p)
            for p in folder.glob("step-*.json")
            if start < int(p.stem.split("-")[1]) <= end
        ),
        key=lambda r: r["step"],
    )
    assert receipts[-1]["step"] == end
    for r in receipts:
        i = r["step"] - 1
        expected = 1e-5 + 0.5 * (1e-4 - 1e-5) * (
            1 + math.cos(math.pi * (i - 2000) / (1500000 - 2000))
        )
        assert r["adam_count"] == i + 1 and abs(r["lr"] - expected) < 1e-12
        assert r["sample_exposure"] == r["step"] * 512
    session = receipts[-1]["training_session_s"] - parent["training_session_s"]
    samples = (end - start) * 512
    wall = {
        k: sum(r[k] for r in receipts)
        for k in ["update_s", "cold_wait_s", "cache_fill_s", "checkpoint_s"]
    }
    # Last receipt samples elapsed immediately before writing its checkpoint.
    wall["other_s"] = session - sum(wall.values())
    nested = {
        k: sum(r[k] for r in receipts)
        for k in ["grad_and_h2d_s", "optimizer_s", "host_wait_s"]
    }
    profiles = [
        r["synchronized_profile"]
        for r in receipts
        if r.get("synchronized_profile", {}).get("microbatches")
    ]
    blocks = [read(p) for p in folder.glob("block-*.json")]
    sync = [b["synchronized_seconds"] for b in blocks if "synchronized_seconds" in b]
    arrays = {
        k: sum(b.get(k, 0) for b in blocks)
        for k in [
            "crop_s",
            "decode_s",
            "render_stft_h2d_return_s",
            "generation_s",
            "read_or_generate_s",
        ]
    }
    return dict(
        start=start,
        end=end,
        presented=samples,
        session_s=session,
        samples_s=samples / session,
        wall_s=wall,
        wall_pct={k: 100 * v / session for k, v in wall.items()},
        inside_update_s=nested,
        peak_allocator_bytes=max(r["peak_device_bytes"] for r in receipts),
        training_profile={
            k: sum(p[k] for p in profiles)
            for k in ["microbatches", "h2d_s", "forward_backward_s"]
        },
        materialized_blocks=dict(Counter(b["origin"] for b in blocks)),
        block_totals_overlapping_s=arrays,
        synchronized_block_count=len(sync),
        synchronized_block_s={
            k: sum(b[k] for b in sync) for k in ["convolution", "stft", "d2h", "h2d"]
        },
    )


def interval(folder, begin, end):
    start = read(folder / f"step-{begin}.json")
    finish = read(folder / f"step-{end}.json")
    rows = [
        read(p) for p in folder.glob("step-*.json") if begin < int(p.stem[5:]) <= end
    ]
    duration = finish["training_session_s"] - start["training_session_s"]
    samples = (end - begin) * 512
    return dict(
        begin=begin,
        end=end,
        updates=end - begin,
        training_session_s=duration,
        samples_per_second=samples / duration,
        wall_pct={
            key: 100 * sum(r[key] for r in rows) / duration
            for key in ("update_s", "cache_fill_s", "cold_wait_s", "checkpoint_s")
        },
    )


def log_span(root, name):
    # statx birth time records the actual original output log creation on this host.
    path = root / name
    born, last = map(
        int, subprocess.check_output(["stat", "-c", "%W %Y", path], text=True).split()
    )
    return (
        {
            "log": name,
            "start_epoch": born,
            "last_write_epoch": last,
            "wall_s": last - born,
        }
        if born > 0
        else {"log": name, "wall_s": None}
    )


def summarize(root, baseline, samples_file):
    first = stage(root / "scratch", 2560, 10000, read(baseline / "step-2560.json"))
    second = stage(
        root / "crossed", 10000, 50000, read(root / "scratch/step-10000.json")
    )
    producer = {}
    for p in root.glob("crossed-cache*.log"):
        completed = [
            ast.literal_eval(line.split(" ", 1)[1])
            for line in p.read_text().splitlines()
            if line.split(" ", 1)[0].isdigit()
        ]
        producer[p.name] = dict(
            blocks=len(completed),
            compressed_bytes=sum(d["bytes"] for d in completed),
            generation_s=sum(d["generation_s"] for d in completed),
            cache_write_s=sum(d["cache_write_s"] for d in completed),
        )
    counters = {}
    rows = [json.loads(line) for line in samples_file.read_text().splitlines()]
    for row in rows:
        for pid, values in row["processes"].items():
            if pid not in counters:
                counters[pid] = [values, values]
            counters[pid][1] = values
    io = {
        k: sum(e[k] - s[k] for s, e in counters.values())
        for k in ["read_bytes", "write_bytes", "user_ticks", "system_ticks"]
    }
    return dict(
        stages=[first, second],
        producer_transition=read(root / "producer-transition.json"),
        intervals=[
            interval(root / "crossed", 19216, 23320),
            interval(root / "crossed", 23320, 50000),
        ],
        local_log_wall_spans=[
            log_span(root, p) for p in ("continue.log", "crossed.log", "support.log")
        ],
        storage_projection_bytes_per_full_population={
            p: round(v["compressed_bytes"] / v["blocks"] * 1500000 / 64)
            for p, v in producer.items()
            if v["blocks"]
        },
        corrected_features=sum(
            read(p).get("corrected_fft_features", 0)
            for p in (root / "crossed").glob("block-*.json")
        ),
        producer=producer,
        partial_process_counters=io,
        process_interval_steps=[rows[0]["step"], rows[-1]["step"]],
        process_clock_ticks_per_second=rows[0]["clk_tck"],
        sampled_system_gpu_utilization_mean_pct=mean(
            float(r["gpu_util_mem"].split(",")[0]) for r in rows
        ),
        equivalent_full_clean_session_h=670000 * 512 / second["samples_s"] / 3600,
        remaining_clean_after_50000_h=620000 * 512 / second["samples_s"] / 3600,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "baseline", "process_samples", "output"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(summarize(a.root, a.baseline, a.process_samples), indent=2) + "\n"
    )
