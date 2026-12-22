"""Post-hoc labels only. Do not pass reference or sweep times into predictors."""

import json, os
import numpy as np
from decode import BASE, EP, HERE, inputs


def save(p, data):
    if p.exists():
        assert p.read_text() == data, p
    else:
        p.write_text(data)


def read(p):
    return json.loads(p.read_text())


def prepare():
    assert not os.getenv("CUDA_VISIBLE_DEVICES")
    row = inputs()
    qc = read(EP / "qc.json")
    meta = read(EP / "episode.json")
    prog = read(BASE / "programs/Buw001/program.json")
    probe = read(EP.parents[1] / meta["probe"] / "probe.json")
    assert (
        prog["source"]["icsi"] == "Buw001"
        and prog["content_len_s"] == 2700
        and not meta["gains"]
    )
    assert (
        not probe["problems"]
        and not qc["issues"]
        and qc["verdict"] == "pass"
        and qc["start_spread_ms"] <= 10
    )
    assert (
        qc["capture_frames"] == row["samples"]
        and meta["status"] == "recorded"
        and meta["play"]["aplay_rc"] == 0
    )
    assert (
        meta["program_sha256"] == prog["sha256"]
        and meta["play"]["frames"] == prog["frames"]
    )
    assert "overrun" not in (EP / "uma16.log").read_text()
    ring = {s: p for s, p, _ in meta["ring"]}
    slots = sorted(qc["slots"], key=lambda z: z["slot"])
    people = {p["id"]: p for p in prog["participants"]}
    assert len(people) == len(slots) == len(ring) == 8 and set(ring.values()) == set(
        people
    )
    assert [s["slot"] for s in slots] == sorted(ring)
    ticks = np.arange((qc["capture_frames"] + 159) // 160) * 160 + 80
    active = np.zeros((len(ticks), 8), bool)
    lex = np.zeros_like(active)
    mask = ticks < qc["capture_frames"]
    ids = []
    stats = []
    for j, z in enumerate(slots):
        s = z["slot"]
        pid = ring[s]
        assert pid == z["participant"]
        ids.append(pid)
        p = people[pid]
        a, b = p["markers_s"]
        v, w = z["start"], z["end"]
        for marker in (v, w):
            assert (
                marker["peak_ratio"] >= 20
                and abs((marker["az"] - probe["slot_az"][s] + 180) % 360 - 180) <= 15
            )
        f = (w["frame"] - v["frame"]) / (b - a)
        assert abs(1e6 * (f / 16000 - 1) - z["drift_ppm"]) < 0.051
        start = v["frame"] + (prog["content_start_s"] - a) * f
        end = start + prog["content_len_s"] * f
        assert 0 < v["frame"] < start < end < w["frame"] < row["samples"]
        mask &= (ticks >= start) & (ticks < end)
        for lo, hi, is_word in p["segments_s"]:
            assert 0 <= lo < hi <= prog["content_len_s"]
            x, y = np.searchsorted(ticks, start + f * np.array([lo, hi]))
            active[x:y, j] = 1
            if is_word:
                lex[x:y, j] = 1
        stats.append(
            dict(
                slot=s,
                id=pid,
                start=start,
                end=end,
                rate=f,
                ppm=z["drift_ppm"],
                segments=len(p["segments_s"]),
                lexical=sum(t[2] for t in p["segments_s"]),
            )
        )
    assert mask.any() and np.all(active[mask].any(0))
    row.update(room="UMA16", spk=ids)
    assert np.flatnonzero(mask)[-1] - np.flatnonzero(mask)[0] + 1 == mask.sum()
    prev = read(BASE / "programs/Bmr031/program.json")
    out = dict(
        shared_with_N01=sorted(set(ids) & {p["id"] for p in prev["participants"]}),
        duration=row["samples"] / 16000,
        score_begin=int(np.flatnonzero(mask)[0]),
        score_end_exclusive=int(np.flatnonzero(mask)[-1] + 1),
        frames=int(mask.sum()),
        slot_timing=stats,
    )
    for name, full in [("ref", active), ("lexical", lex)]:
        y = full[mask]
        out[name] = dict(
            count=np.bincount(y.sum(1)).tolist(),
            speakers=y.sum(0).tolist(),
            speaker_s=float(y.sum() / 100),
            overlap_s=float((y.sum(1) > 1).sum() / 100),
        )
        p = HERE / (name + ".npz")
        if p.exists():
            with np.load(p) as z:
                assert np.array_equal(mask, z["mask"]) and np.array_equal(y, z["y"])
        else:
            np.savez_compressed(p, mask=mask, y=y)
    save(HERE / "integrity.json", json.dumps(out, indent=2) + "\n")
    save(HERE / "uma.json", json.dumps([row], indent=2) + "\n")
    print({k: v for k, v in out.items() if k != "slot_timing"})


if __name__ == "__main__":
    prepare()
