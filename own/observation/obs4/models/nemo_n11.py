"""N11 A3 inference. The only input is channel 0 PCM. No reference access."""

import numpy as np
import torch
import subprocess
import json
import time
from pathlib import Path
from inference.acoustic import compact
from models.nemo import Nemotron

root = Path("../../../uma16-data-gen/data/N11_2026-12-12/episodes/A3")
out = Path("results/raw")


def channel0(path):
    audio = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-af",
            "pan=mono|c0=c0",
            "-f",
            "f32le",
            "-",
        ]
    )
    return np.frombuffer(audio, "<f4")


def run():
    t0 = time.perf_counter()
    x = np.concatenate([channel0(f) for f in sorted(root.glob("uma16-*.wv"))])
    n = len(x)
    x = np.pad(x, (0, -n % 3840))
    print(n, len(x))
    t1 = time.perf_counter()
    free, total = torch.cuda.mem_get_info()
    assert free > 1300 * 2**20
    torch.cuda.set_per_process_memory_fraction(700 * 2**20 / total)
    m = Nemotron("0.32", "cuda")
    t2 = time.perf_counter()
    times = []
    record = []
    for i, (_, d, t) in enumerate(m.stream(x[None])):
        record.append(compact(d))
        times.append(t)
        if i % 500 == 0:
            print(i, time.perf_counter() - t2, torch.cuda.max_memory_allocated())
    elapsed = time.perf_counter() - t2
    features = {k: np.concatenate([d[k][0] for d in record]) for k in record[0]}
    assert features["p"].shape == (len(x) // 160, 8)
    assert features["h"].shape == (len(x) // 3840, 192)
    assert features["activity"].shape == (len(x) // 3840, 3)
    meta = dict(
        samples=n,
        padded=len(x),
        seconds=n / 16000,
        decode=t1 - t0,
        load=t2 - t1,
        elapsed=elapsed,
        rtf=elapsed / (n / 16000),
        p_ms=np.percentile(np.array(times) * 1e3, [50, 95, 99]).tolist(),
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    np.savez(out / "nemo_N11_timings.npz", timings=times)
    (out / "nemo_N11_timings.json").write_text(json.dumps(meta, indent=2) + "\n")
    np.savez(out / "nemo_N11_partial.npz", **features)
    (out / "nemo_N11_partial.npz").replace(out / "ac_N11.npz")
    print(meta)


if __name__ == "__main__":
    run()
