"""RQ1 post hoc conditions, independent of the deployment policy."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from models.nemo_score import reference


def anchors(y, assigned, mask):
    """E1–E5 diagnostic population as defined by evaluation/n01.py."""
    z = np.load("results/raw/N01_spatial.npz")
    t = z["pos"][:, None] // 160 + np.arange(24) - np.flatnonzero(mask)[0]
    d, w = z["d"], z["w"]
    assert y[t, d[:, None]].all() and y[t, w[:, None]].all()
    assert np.all(y[t].sum(-1) == 2)
    weak = assigned[t, w[:, None]]
    strong = assigned[t, d[:, None]]
    # Report marginal recall on all 10 ms frames inside a 240 ms diagnostic window.
    gap = z["gap"]
    angle = abs((z["deg"][w] - z["deg"][d] + 180) % 360 - 180)

    def rates(sel):
        out = dict(blocks=int(sel.sum()), frames=int(sel.sum() * 24))
        if sel.any():
            out.update(
                weak=float(weak[sel].mean()),
                dominant=float(strong[sel].mean()),
                both=float((weak[sel] & strong[sel]).mean()),
            )
        return out

    def by(v, edges):
        return [
            dict(
                min_inclusive=lower,
                max_exclusive=r,
                **rates((lower <= v) & (v < (np.inf if r is None else r))),
            )
            for lower, r in zip(edges, edges[1:])
        ]

    return dict(
        overall=rates(gap >= 0),
        gap_db=by(gap, [0, 3, 6, 12, 18, 24, None]),
        seat_angle_deg=by(angle, [0, 15, 30, 60, 90, None]),
    )


def duration(y, assigned):
    """Collapse uninterrupted same-speaker annotation frames into contiguous activity runs."""
    bins = np.array([25, 50, 75, 100, 200, np.inf])
    rows = [
        dict(
            max_inclusive_s=None if not np.isfinite(b) else float(b * 0.01),
            events=0,
            frames=0,
            recovered_frames=0,
            events_any=0,
            events_half=0,
        )
        for b in bins
    ]
    for i in range(y.shape[1]):
        transitions = np.flatnonzero(np.diff(np.r_[False, y[:, i], False]))
        for first, last in transitions.reshape(-1, 2):
            n = int(last - first)
            correct = int(assigned[first:last, i].sum())
            row = rows[np.searchsorted(bins, n)]
            row["events"] += 1
            row["frames"] += n
            row["recovered_frames"] += correct
            row["events_any"] += int(correct > 0)
            row["events_half"] += int(correct * 2 >= n)
    for r in rows:
        r["id_frame_recall"] = (
            r["recovered_frames"] / r["frames"] if r["frames"] else None
        )
    return rows


def metrics(model):
    ls = model == "ls"
    p = np.load(
        "results/raw/nemo_lseend.npz" if ls else f"results/raw/nemo_N01_{model}.npz"
    )["p"]
    if ls:
        p = np.repeat(p, 10, axis=0)[:272701]
    mask, y, ids = reference(len(p), False)
    hyp = p[mask] >= 0.5
    u, v = linear_sum_assignment(-y.astype(float).T @ hyp.astype(float))
    assigned = np.zeros_like(y)
    assigned[:, u] = hyp[:, v]
    return dict(levels=anchors(y, assigned, mask), runs=duration(y, assigned))


if __name__ == "__main__":
    import sys

    data = {model: metrics(model) for model in sys.argv[1:] or ["0.32"]}
    Path("results/raw/nemo_breakdown.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )
    print(data)
