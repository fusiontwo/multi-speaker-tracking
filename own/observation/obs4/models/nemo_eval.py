from models.nemo import BUFFERS, Nemotron, N01, ROOT, n01
import argparse
import json
import torch
from pathlib import Path
from time import perf_counter
import numpy as np
import os


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer", choices=BUFFERS, default="0.32")
    parser.add_argument("--limit", type=float)
    args = parser.parse_args()
    device = "cuda" if os.getenv("NEMO_GPU") else "cpu"
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        print("free", free, "total", total)
        assert free > 1300 * 2**20
        torch.cuda.set_per_process_memory_fraction(700 * 2**20 / total)
    m = Nemotron(args.buffer, device)
    audio = n01()
    if args.limit:
        audio = audio[:, : round(16000 * args.limit)]
    print("duration", audio.size / 16000)
    t0 = perf_counter()
    timings = []
    out = {}
    for pos, chunk, t in m.stream(audio):
        timings.append(t)
        for key, val in chunk.items():
            if key not in out:
                out[key] = np.empty(
                    ((audio.size + 159) // 160, val.shape[-1]), np.float32
                )
            out[key][pos // 160 : pos // 160 + val.shape[1]] = val[0]
        if len(timings) in [1, 10, 50, 100, 200] or len(timings) % 500 == 0:
            print(
                f"{len(timings)} steps wall={perf_counter() - t0:.2f} s, RTF={sum(timings) / (len(timings) * m.hop * 0.01):.4f}",
                torch.cuda.max_memory_allocated(),
                torch.cuda.max_memory_reserved(),
            )
    elapsed = perf_counter() - t0
    stem = ROOT / f"results/raw/nemo_N01_{args.buffer}"
    if args.limit:
        stem = Path(str(stem) + f"_limit{args.limit}")
    np.savez(str(stem) + ".npz", **out, timings=timings)
    result = dict(
        pcm=str(N01.resolve()),
        frames=int(audio.size),
        device=device,
        buffer=args.buffer,
        hop_ms=m.hop * 10,
        elapsed_s=elapsed,
        rtf=elapsed / (audio.size / 16000),
        step_ms=np.percentile(np.asarray(timings) * 1e3, [50, 95, 99]).tolist(),
        params=sum(t.numel() for t in m.m.parameters()),
        cuda_allocated=int(torch.cuda.max_memory_allocated()),
        cuda_reserved=int(torch.cuda.max_memory_reserved()),
        sha=m.sha,
        torch=torch.__version__,
    )
    print(result)
    Path(str(stem) + ".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
