"""Independent post-hoc evaluation of frozen bitsets, no project imports."""

from pathlib import Path
import os, hashlib, csv, json
import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from decimal import Decimal

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def reference(job, r):
    mid, spk = r["id"], r["spk"]
    assert digest(r["annot"]) == r["refsha"]
    assert len(r["paths"]) == len(r["sha"])
    for p, h in zip(r["paths"], r["sha"]):
        assert digest(p) == h
        info = sf.info(p)
        assert info.samplerate == 16000 and info.frames == r["frames"]
        assert info.channels == (7 if job == "ov30" else 1)
    t = (r["frames"] + 159) // 160
    assert t > 0 and len(set(spk)) == len(spk)
    y = np.zeros((t, len(spk)), bool)
    z = np.zeros_like(y)
    parts = [l.split() for l in Path(r["annot"]).read_text().splitlines() if l.strip()]
    source = mid if job == "ov30" else "S" + mid[4:] + "107"
    if job == "ov30":
        meeting = Path(r["paths"][0]).parents[1] / "transcription/meeting_info.txt"
        raw = [l.split()[:3] for l in meeting.read_text().splitlines()[1:] if l.strip()]
        assert len(parts) == len(raw)
    for i, p in enumerate(parts):
        assert p[:3] == ["SPEAKER", source, "1"]
        lo = Decimal(p[3])
        hi = lo + Decimal(p[4])
        k = spk.index(p[7])
        assert 0 <= lo < hi and hi * 16000 <= r["frames"] + 1
        if job == "ov30":
            a, b, s = raw[i]
            assert (Decimal(a), Decimal(b), s) == (lo, hi, p[7])

        def exact(sec):
            # First 10 ms midpoint at or after the boundary.
            return (int(sec * 1000000) + 4999) // 10000

        z[exact(lo) : exact(hi), k] = True
        left = float(p[3])
        right = left + float(p[4])
        y[int(np.ceil(100 * left - 0.5)) : int(np.ceil(100 * right - 0.5)), k] = True
    assert y.any(0).all()
    return y, z, len(parts)


def assign(y, h):
    inter = y.T.astype(float) @ h.astype(float)
    rr, cc = linear_sum_assignment(-inter)
    target = np.zeros_like(h)
    target[:, cc] = y[:, rr]
    return target, cc, inter[rr, cc]


def count(y, h, base, original, bc):
    target, slots, weights = assign(y, h)
    n = y.sum(1)
    q = h.sum(1)
    hit = (target & h).sum(1)
    ov = n >= 2
    err = np.maximum(n, q) - hit
    miss = (n - q).clip(0)
    fa = (q - n).clip(0)
    good = original & base
    missed = original & ~base
    exact = (original == base).all(1)
    strict = (n == 2) & (base.sum(1) == 1) & good.any(1)
    rec = h & missed
    bad = h & ~base & ~original
    damage = good & ~h
    return dict(
        frames=len(n),
        ref=n.sum(),
        pred=q.sum(),
        err=err.sum(),
        miss=miss.sum(),
        fa=fa.sum(),
        conf=(err - fa - miss).sum(),
        hits=hit.sum(),
        ov_n=ov.sum(),
        ov_ref=n[ov].sum(),
        ov_err=err[ov].sum(),
        single_err=err[~ov].sum(),
        single_ref=n[~ov].sum(),
        missed=missed.sum(),
        correct=good.sum(),
        recovered=rec.sum(),
        damage=damage.sum(),
        fp=bad.sum(),
        net=rec.sum() - damage.sum() - bad.sum(),
        exact=exact.sum(),
        spoiled=(h[exact] != base[exact]).any(1).sum(),
        lost=(weights == 0).sum(),
        strict=strict.sum(),
        rescued=rec[strict].sum(),
        dual=(n == 2).sum(),
        both=((n == 2) & (hit == 2)).sum(),
        count_err=abs(q - n).sum(),
        swaps=int(not np.array_equal(bc, slots)),
    )


def predictions(z, p):
    b = np.packbits(p >= 0.5, axis=-1)
    assert np.array_equal(b, z["hyp_nemotron"])
    assert np.array_equal(z["hyp_fixed"], z["hyp_A"])
    a = z["action_route"]
    assert np.array_equal(a, np.argmax(z["utility"], axis=1))
    assert np.array_equal(
        z["hyp_route"], np.where(a[:, None, None] == 1, z["hyp_B"], z["hyp_A"])
    )
    slot = z["slot"].astype(int).reshape(-1, 24)
    valid = z["valid"].reshape(-1, 24)
    h = p.reshape(-1, 3, 8, 8)
    single = (h >= 0.5).sum(-1) == 1

    # Two disjoint sets of frames, one proposed ID per 80ms and branch.
    def reconstruct(where):
        eligible = where[..., None] & (h < 0.5)
        return np.where(eligible, h, -1).max(2).argmax(2)[:, :, None]

    expected = np.where(single, reconstruct(single), reconstruct(~single)).reshape(
        -1, 24
    )
    assert np.array_equal(slot, expected)
    assert np.array_equal(
        valid, np.take_along_axis(p, slot[..., None], axis=2)[..., 0] < 0.5
    )
    s = single.reshape(-1, 24, 1)
    assert np.array_equal(z["hyp_tuned"], np.packbits(p >= 0.36, axis=-1))
    assert np.array_equal(z["hyp_route"], z["hyp_v13_same"] | z["hyp_reserve"])
    assert np.array_equal(
        z["hyp_route"], z["hyp_silence_only"] | z["hyp_multiple_only"]
    )
    assert np.array_equal(z["hyp_v13_same"], np.where(s, z["hyp_route"], b))
    assert np.array_equal(z["hyp_reserve"], np.where(~s, z["hyp_route"], b))
    assert np.array_equal(z["hyp_v13"], np.where(s, z["hyp_unchanged_policy"], b))
    for key in (
        "A",
        "B",
        "route",
        "v13",
        "v13_same",
        "reserve",
        "unchanged_policy",
        "acoustic_reserve",
    ):
        x = z["hyp_" + key]
        assert np.all((x & b) == b)
        changed = (x != b).reshape(-1, 24)
        assert np.all(valid[changed])
        assert np.array_equal((x ^ b).reshape(-1, 24)[changed], (128 >> slot)[changed])
    keys = [k[4:] for k in z.files if k.startswith("hyp_")]
    return {
        k: np.unpackbits(z["hyp_" + k], axis=2).reshape(-1, 8).astype(bool)
        for k in keys
        if "hyp_" + k in z
    }


def main():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    audit = []
    assert (BASE / "v14/results/ov30/paired.csv").is_file()
    rows = []
    for job, file in [("ov30", "ov30/ov30")]:
        path = BASE / "v14" / (file + ".json")
        locks = path.parent / ("manifest.sha256" if job == "primary" else "SHA256SUMS")
        assert any(
            l.split()[0] == digest(path) and Path(l.split()[1]).resolve() == path
            for l in locks.read_text().splitlines()
        )
        records = json.loads(path.read_text())
        assert (
            len(records)
            == len({r["id"] for r in records})
            == (10 if job == "primary" else 9)
        )
        for r in records:
            mid = r["id"]
            y, tick, nseg = reference(job, r)
            with (
                np.load(BASE / "v14/cache" / (mid + "_ac.npz")) as ac,
                np.load(BASE / "v14/cache" / (mid + ".npz")) as d,
            ):
                p = d["p"]
                assert (
                    np.array_equal(p.reshape(-1, 8), ac["p"]) and p.dtype == np.float32
                )
                assert p.shape == ((len(y) + 23) // 24, 24, 8)
                assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            for ver in ["v14"]:
                with np.load(BASE / ver / "results" / (mid + ".npz")) as z:
                    hyps = predictions(z, p)
                    action = z["action_route"]
                    u = z["utility"]
                base = hyps["nemotron"][: len(y)]
                for mode, ref in [("float", y), ("exact", tick)]:
                    original, bc, w = assign(ref, base)
                    if mode == "float":
                        a, b = [hyps[k][: len(y)] for k in ["A", "B"]]
                        audit.append(
                            dict(
                                job=job,
                                ver=ver,
                                id=mid,
                                room=r["room"],
                                samples=r["frames"],
                                frames=len(ref),
                                pad=24 * len(p) - len(ref),
                                segments=nseg,
                                timing_diff=(tick != y).sum(),
                                unanchored=(w == 0).sum(),
                                total_blocks=len(p),
                                ties=(u[:, 0] == u[:, 1]).sum(),
                                choose_B=action.sum(),
                                differing_frames=(a != b).any(1).sum(),
                                disagreements_route_A=(hyps["route"][: len(y)] != a)
                                .any(1)
                                .sum(),
                            )
                        )
                    for k, h in hyps.items():
                        if mode == "exact" and k not in (
                            "nemotron",
                            "A",
                            "route",
                            "v13",
                        ):
                            continue
                        result = count(ref, h[: len(y)], base, original, bc)
                        rows.append(
                            dict(
                                job=job,
                                ver=ver,
                                id=mid,
                                room=r["room"],
                                timing=mode,
                                model=k,
                                **result,
                            )
                        )
            print(mid, flush=True)
    write("rows.csv", rows)
    write("audit.csv", audit)


if __name__ == "__main__":
    main()
