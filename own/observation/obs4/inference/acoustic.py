from models.nemo import Nemotron
import torch, numpy as np, time, soundfile as sf, sys
from data.scenes import manifest, RAW, atomic


def compact(d):
    p = d["p"]
    b, t, _ = p.shape

    def avg(k):
        v = d[k]
        return v.reshape(b, t // 24, 24, -1).mean(2).astype("f2")

    return dict(p=p, h=avg("h"), activity=avg("activity"))


def synth(m):
    for split, n in [("train", 32), ("dev", 8), ("test", 24)]:
        for i in range(n):
            file = RAW / f"ac_{split}_{i:04}.npz"
            if file.exists():
                continue
            x = np.load(RAW / f"audio_{split}_{i:04}.npz")["x"][:, :, 0].copy()
            atomic(file, **compact(m.infer(x)))
            if i % 4 == 0:
                print(file, time.time() - t0)


def real(m, split, batch=None):
    rows = manifest("real", split)
    rows = [r for r in rows if not (RAW / f"ac_{r['id']}.npz").exists()]
    if not rows:
        return
    if batch is not None:
        assert batch > 0
        rows = rows[:batch]

    def load(r):
        x, s = sf.read(r["paths"][0], dtype="float32", always_2d=True)
        assert s == 16000
        return x[:, 0].copy()

    wave = [load(r) for r in rows]
    ns = [len(x) for x in wave]
    audio = np.zeros((len(rows), ((max(ns) + 3839) // 3840) * 3840), "f")
    for i, x in enumerate(wave):
        audio[i, : len(x)] = x
    del wave
    parts = []
    for i, (_, d, dt) in enumerate(m.stream(audio)):
        parts.append(compact(d))
        if i % 250 == 0:
            print(
                split,
                len(rows),
                i,
                audio.shape[1] // 3840,
                dt,
                time.time() - t0,
                torch.cuda.max_memory_reserved(),
            )
    for j, r in enumerate(rows):
        n = (ns[j] + 3839) // 3840
        atomic(
            RAW / f"ac_{r['id']}.npz",
            **{k: np.concatenate([d[k][j] for d in parts[:n]]) for k in parts[0]},
        )


if __name__ == "__main__":
    t0 = time.time()
    free, total = torch.cuda.mem_get_info()
    assert free > 4500 * 2**20
    torch.cuda.set_per_process_memory_fraction(min(free * 0.6, 6200 * 2**20) / total)
    m = Nemotron("0.32", "cuda")
    for arg in sys.argv[1:]:
        if arg == "synth":
            synth(m)
        elif arg == "test-batched":
            for _ in manifest("real", "test"):
                real(m, "test", batch=4)
        else:
            real(m, arg)
    print("done", time.time() - t0)
