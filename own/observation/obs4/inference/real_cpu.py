"""Member-level CPU replay. Stores periodic causal prefixes and resumes only after complete batches."""

import torch, time, json
from models.nemo import Nemotron
from inference.acoustic import compact
from data.scenes import manifest, atomic, RAW, np, sf
from pathlib import Path

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
K = json.load(open("configs/cpu_holdout.json"))["blocks"]
m = Nemotron("0.32", "cpu")
rows = manifest("real", "test")
for j in range(0, len(rows), 4):
    group = rows[j : j + 4]

    def path(r):
        return RAW / f"ac_prefix_{r['id']}.npz"

    if all(path(r).exists() for r in group):
        continue
    audio = np.stack(
        [
            sf.read(r["paths"][0], frames=K * 3840 + 1440, dtype="float32")[0][:, 0]
            for r in group
        ]
    )
    parts = []
    start = time.perf_counter()
    for i, (_, d, t) in enumerate(m.stream(audio)):
        parts.append(compact(d))
        if (i + 1) % 25 == 0:
            print("CPU", j, i + 1, time.perf_counter() - start, flush=True)
        if i + 1 == K:
            break
    for b, r in enumerate(group):
        atomic(
            path(r), **{k: np.concatenate([u[k][b] for u in parts]) for k in parts[0]}
        )
