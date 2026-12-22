"""Extract local spatial maps and frozen PhaseCoder on PCM, without reference files."""

from data.scenes import manifest, RAW, atomic, ring
from models.spatial import UMA, observe, groups
import soundfile as sf, numpy as np, sys, time, torch
from models.phase import PhaseCoder
from pathlib import Path

N01 = Path("../../../uma16-data-gen/data/N01_2026-11-25/episodes/A1")


def records(split):
    if split == "n01":
        return [
            dict(paths=sorted((N01 / "unzipped_16channel").glob("*.wav")), id="N01")
        ]
    return manifest("real", split)


def array(m):
    if m == 16:
        return UMA
    if m == 7:
        return np.vstack([np.zeros((1, 3), "f"), ring(6, 0.0425)])
    return ring(8, 0.05)


def stream(row, blocks=96):
    files = [sf.SoundFile(p) for p in row["paths"]]
    assert len({len(f) for f in files}) == 1 and all(
        f.samplerate == 16000 for f in files
    )
    try:
        for start in range(0, len(files[0]), blocks * 3840):
            x = np.concatenate(
                [f.read(blocks * 3840, dtype="float32", always_2d=True) for f in files],
                1,
            )
            if len(x) % 3840:
                x = np.pad(x, [(0, -len(x) % 3840), (0, 0)])
            yield x.reshape(-1, 3840, x.shape[-1])
    finally:
        for f in files:
            f.close()


def extract(row, m):
    dest = RAW / f"array_{row['id']}.npz"
    if dest.exists():
        return
    history = None
    out = []
    for x in stream(row):
        n = x.shape[-1]
        xyz = array(n)
        g = groups(n, 4)[0]
        dist = 0.30 if n == 16 else 2.0
        if history is None:
            history = np.zeros((160, n), "f")
        w = np.r_[history, x.reshape(-1, n)][:, g]
        history = x[-1, -160:]
        pcm = (
            np.lib.stride_tricks.sliding_window_view(w, 4000, axis=0)[::3840]
            .transpose(0, 2, 1)
            .copy()
        )
        d = m(pcm, xyz[g])
        s = {k: d[k].cpu().numpy().astype("f2") for k in ["az", "cls", "mean", "emb"]}
        for method in ["adaptive", "fixed"]:
            s[method] = observe(x, xyz, method=method, dist=dist).astype("f2")
        out.append(s)
    atomic(dest, **{k: np.concatenate([p[k] for p in out]) for k in out[0]})
    print(dest, time.time() - start, torch.cuda.max_memory_reserved(), flush=True)


if __name__ == "__main__":
    start = time.time()
    free, total = torch.cuda.mem_get_info()
    assert free > 2000 * 2**20
    torch.cuda.set_per_process_memory_fraction(1800 * 2**20 / total)
    m = PhaseCoder().cuda()
    for split in sys.argv[1:]:
        for r in records(split):
            extract(r, m)
