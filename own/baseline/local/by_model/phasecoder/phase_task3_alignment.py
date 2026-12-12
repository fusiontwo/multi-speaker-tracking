"""Check moving-source geometry against the actual sample clocks using saved RAW probabilities."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_replay import evaluation as E, ARCHIVE


def check(out):
    folder = ARCHIVE / "locata"
    rows = []
    for rec in json.loads((folder / "recordings.json").read_text())["recordings"]:
        name = rec["recording"]
        if "/task3/" not in name:
            continue
        ref = E.locata_source(name)

        def read(leaf):
            data = ref.read(f"{name}/benchmark2/{leaf}")
            assert hashlib.sha256(data).hexdigest() == rec["files_sha256"][leaf]
            return data

        def table(leaf):
            return np.genfromtxt(io.BytesIO(read(leaf)), names=True)

        post_file = folder / (rec["tag"] + ".npz")
        assert hashlib.sha256(post_file.read_bytes()).hexdigest() == rec["npz_sha256"]
        with np.load(post_file) as z:
            p = z["post__raw"]
            gt = z["truth"][:, 0]
            vad = z["vad_fraction"][:, 0]
        track = table("required_time.txt")
        pose = table("position_array_benchmark2.txt")
        pos = table("position_source_" + rec["sources"][0] + ".txt")
        xyz = lambda t: np.column_stack([t[k] for k in "xyz"])
        t = E.rs.tod(track)
        for series in (pose, pos):
            np.testing.assert_allclose(E.rs.tod(series), t, rtol=0, atol=1e-6)
        rot = np.stack(
            [pose[f"rotation_{i}{j}"] for i in (1, 2, 3) for j in (1, 2, 3)], axis=-1
        ).reshape(-1, 3, 3)
        centroid = np.mean(
            [
                np.column_stack([pose[f"mic{i}_{k}"] for k in "xyz"])
                for i in range(1, 9)
            ],
            axis=0,
        )
        local = np.einsum("tji,tj->ti", rot, xyz(pos) - centroid)
        valid = (track["valid_flag"] == 1) & np.isfinite(local).all(1)
        tt, ix = np.unique(t[valid], return_index=True)
        loc = local[valid][ix]
        rad = np.unwrap(np.arctan2(loc[:, 1], loc[:, 0]))
        stamps = np.loadtxt(
            io.BytesIO(read("audio_array_timestamps_benchmark2.txt")),
            skiprows=1,
            usecols=(3, 4, 5),
        )
        clock = stamps @ np.array([3600, 60, 1])
        start = np.arange(len(p)) * 12000
        center = (clock[start + 5999] + clock[start + 6000]) / 2

        def angle(ts):
            a = (np.degrees(np.interp(ts, tt, rad)) + 180) % 360 - 180
            ix = tt.searchsorted(ts).clip(1, len(tt) - 1)
            ok = (
                (ts >= tt[0])
                & (ts <= tt[-1])
                & (np.minimum(abs(ts - tt[ix]), abs(ts - tt[ix - 1])) <= 0.25)
            )
            return np.where(ok, a, np.nan)

        centered = angle(center)
        np.testing.assert_allclose(centered, gt, atol=1e-6, rtol=0, equal_nan=True)
        cart = np.stack([np.interp(center, tt, loc[:, i]) for i in (0, 1)])
        estimates = {
            "start": angle(clock[start]),
            "center": centered,
            "end": angle(clock[start + 11999]),
            "cartesian_center": np.where(
                np.isfinite(centered), np.degrees(np.arctan2(cart[1], cart[0])), np.nan
            ),
        }
        for i in range(len(p)):
            rows.append(
                dict(
                    recording=name,
                    window=i,
                    center_s=float(center[i] - clock[0]),
                    activity=float(vad[i]),
                    emitted=bool(p[i].argmax() != 37),
                    forced_deg=int(p[i, :37].argmax() * 10 - 180),
                    **{
                        k: float(v[i]) if np.isfinite(v[i]) else None
                        for k, v in estimates.items()
                    },
                )
            )
        if hasattr(ref, "z"):
            ref.z.close()
    active = [r for r in rows if r["center"] is not None and r["activity"] >= 2 / 3]

    def err(r, k):
        return abs((r[k] - r["forced_deg"] + 180) % 360 - 180)

    def aggregate(key, records):
        vals = {
            name: np.mean([err(r, key) for r in records if r["recording"] == name])
            for name in sorted({r["recording"] for r in records})
        }
        return float(
            np.mean(
                [
                    np.mean([v for n, v in vals.items() if n.startswith(split + "/")])
                    for split in ("dev", "eval")
                ]
            )
        )

    assert (
        len(active) == 439
        and abs(aggregate("center", active) - 10.982916544514755) < 1e-6
    )
    common = [
        r for r in active if all(r[k] is not None for k in ("start", "center", "end"))
    ]
    emit = [r for r in active if r["emitted"]]
    out.write_text(
        json.dumps(
            dict(
                registered_candidate=aggregate("center", active),
                active=len(active),
                emitted=len(emit),
                hits=sum(err(r, "center") <= 10 for r in emit),
                common_windows=len(common),
                same_mask_mae={
                    k: aggregate(k, common)
                    for k in ("start", "center", "end", "cartesian_center")
                },
                windows=rows,
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    check(ap.parse_args().output)
