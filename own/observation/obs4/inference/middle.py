"""Additional fixed midpoint stress test after discovering introductory-speech bias. No reference input."""

import json, hashlib, time
from pathlib import Path
import torch, soundfile as sf, numpy as np
from data.scenes import RAW, atomic, manifest
from models.nemo import Nemotron
from models.phase import PhaseCoder
from inference.acoustic import compact
from inference.arrays import array
from models.spatial import observe, groups, bank, directional, spectrum
from models.scout import scout

K = 64


def setup():
    rows = []
    for r in manifest("real", "test"):
        f = r["paths"][0]
        start = (sf.info(f).frames // 7680 - K // 2) * 3840
        rows.append(
            dict(id="middle_" + r["id"], path=f, sha=r["sha"][0], start=start, blocks=K)
        )
    path = Path("data/manifests/middle.json")
    txt = json.dumps(rows, indent=2)
    if path.exists():
        assert path.read_text() == txt
    else:
        path.write_text(txt)
    Path("configs/middle.sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest() + "  " + str(path) + "\n"
    )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(2)
    import sys

    if "ali" in sys.argv:
        torch.set_num_threads(1)
        rows = [
            dict(id=r["id"], path=r["paths"][0], start=r["start"])
            for r in json.load(open("data/manifests/ali.json"))
        ]
    else:
        rows = setup()
    model = Nemotron()
    phase = PhaseCoder()
    assert not torch.cuda.is_available()
    start = time.time()
    for k in range(0, len(rows), 4):
        chunk = rows[k : k + 4]
        if all((RAW / f"ac_{row['id']}.npz").exists() for row in chunk):
            continue
        batch = []
        for r in chunk:
            x, sr = sf.read(
                r["path"], start=r["start"], frames=K * 3840 + 1440, dtype="float32"
            )
            assert sr == 16000 and x.shape[1] == 8
            batch.append(x[:, 0].copy())
            x = x[: 3840 * K].reshape(K, 3840, 8)
            xyz = array(8)
            g = groups(8, 4)
            w = np.pad(x.reshape(-1, 8)[:, g[0]], [(160, 0), (0, 0)])
            blocks = (
                np.lib.stride_tricks.sliding_window_view(w, 4000, axis=0)[::3840]
                .transpose(0, 2, 1)
                .copy()
            )
            d = phase(blocks, xyz[g[0]])
            atomic(
                RAW / f"array_{r['id']}.npz",
                **{key: d[key].numpy().astype("f2") for key in ["mean", "az"]},
                adaptive=observe(x, xyz).astype("f2"),
            )
            feats = {"scout": scout(x)}
            for label, ids in zip(["a", "b", "allch"], [g[0], g[1], np.arange(8)]):
                feats[label] = directional(
                    spectrum(x[:, :, ids]), bank(xyz[ids])
                ).astype("f2")
            atomic(RAW / f"choices_{r['id']}.npz", **feats)
        parts = []
        for i, (_, d, _) in enumerate(model.stream(np.stack(batch))):
            parts.append(compact(d))
            if i == K - 1:
                break
        for j, r in enumerate(chunk):
            atomic(
                RAW / f"ac_{r['id']}.npz",
                **{key: np.concatenate([p[key][j] for p in parts]) for key in parts[0]},
            )
        print(k + 4, time.time() - start, flush=True)
