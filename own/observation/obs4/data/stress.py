"""Prospective fault stress, separate unseen utterances for the post-review treatment contrast."""

from data.scenes import *
from data.freeze import root, digest


def freeze_stress():
    used = {
        p
        for s in ("train", "dev", "test", "confirm")
        for r in manifest("synth", s)
        for p in r["sha"]
    }
    rng = np.random.default_rng(1904)
    files = sorted(
        (root / "librispeech-spatex-train/LibriSpeech/test-clean").glob("*/*/*.flac")
    )
    rng.shuffle(files)
    sel = []
    rows = []
    for f in files:
        if sf.info(f).frames < 40000 or digest(f) in used:
            continue
        if sel and sel[0].parent.parent == f.parent.parent:
            continue
        used.add(digest(f))
        sel.append(f)
        if len(sel) == 2:
            i = len(rows)
            rows.append(
                dict(
                    id=f"stress{i:04}",
                    paths=list(map(str, sel)),
                    sha=list(map(digest, sel)),
                    spk=[p.parent.parent.name for p in sel],
                    radius=0.052,
                    seed=42000 + i,
                    room=f"stress{i}",
                    failed=int(rng.integers(8)),
                    fault="drop" if i % 2 == 0 else "noise",
                )
            )
            sel = []
        if len(rows) >= 64:
            break
    assert len(rows) == 64
    path = Path("data/manifests/stress.jsonl")
    txt = "".join(json.dumps(r) + "\n" for r in rows)
    if path.exists():
        assert path.read_text() == txt
    else:
        path.write_text(txt)
    Path("configs/stress.sha256").write_text(f"{digest(path)}  {path}\n")
    return rows


def make(row):
    rng = np.random.default_rng(row["seed"])
    room = rng.uniform([4, 4, 3], [8, 7, 4])
    xyz = ring(8, row["radius"])
    az = rng.uniform(0, 360, 2)
    gap = rng.uniform(0, 24)
    rt = rng.uniform(0.3, 0.9)
    a = np.zeros((92160, 8), "f")
    src = []
    activity = []
    for j, path in enumerate(row["paths"]):
        wave = sf.read(path, dtype="float32")[0]
        wave = wave[: min(len(wave), 66560)]
        wave = wave / max(np.std(wave), 1e-6)
        new = np.zeros(92160, "f")
        start = 1600 if j == 0 else min(30000, len(wave) // 2)
        start = min(start, 92160 - len(wave))
        new[start : start + len(wave)] = wave * (10 ** (-gap * j / 20))
        im = oaconvolve(new[:, None], response(xyz, room, az[j], rng, rt), axes=0)[
            : len(new)
        ]
        src.append(im)
        a += im
        activity.append((new.reshape(-1, 160) ** 2).mean(1) > new.var() * 1e-3)
    a += 0.015 * rng.standard_normal(a.shape, dtype="f")
    a *= 10 ** (rng.uniform(-6, 6, 8) / 20)
    bad = row["failed"]
    a[:, bad] = (
        0 if row["fault"] == "drop" else rng.standard_normal(len(a), dtype="f") * 0.4
    )
    power = np.stack([(v[:, 0].reshape(-1, 160) ** 2).mean(1) for v in src], 1)
    return dict(
        x=0.9 * a / abs(a).max(), y=np.stack(activity, 1), power=power, az=az, xyz=xyz
    )


if __name__ == "__main__":
    rows = freeze_stress()
    for i in range(4):
        d = stack([make(row) for row in rows[16 * i : 16 * i + 16]])
        atomic(RAW / f"audio_stress_{i:04}.npz", **d)
