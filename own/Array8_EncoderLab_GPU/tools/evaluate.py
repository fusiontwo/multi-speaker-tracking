"""Post-stream scoring. Reference data is never used by the inference modules."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def reference(path, start, frames):
    activity = defaultdict(lambda: np.zeros(frames, dtype=np.int32))
    grid = start + (np.arange(frames) + 0.5) / 100
    for row in path.read_text().splitlines():
        fields = row.split()
        a, duration = map(float, fields[3:5])
        lo, hi = np.searchsorted(grid, [a, a + duration])
        if hi > lo:
            activity[fields[7]][lo:hi] = 1
    return np.array(list(activity.values()), dtype=np.int32).reshape(-1, frames)


def der(ref, hyp):
    # No collar. Count overlap in speaker frames on a 10 ms midpoint grid.
    overlap = ref @ hyp.astype(np.int32)
    correct = overlap[linear_sum_assignment(overlap, maximize=True)].sum()
    r, h = ref.sum(0), hyp.sum(1)
    miss = np.maximum(r - h, 0).sum()
    fa = np.maximum(h - r, 0).sum()
    confusion = np.minimum(r, h).sum() - correct
    return np.array([miss, fa, confusion]), int(r.sum())


def pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "N/A"


def report(meeting, start, transcripts, activities, times, *, rttm=None):
    tracks = {n: np.concatenate(rows) for n, rows in activities.items()}
    frames = len(next(iter(tracks.values())))
    ref = reference(rttm, start, frames) if rttm is not None else None
    if ref is not None:
        print(f"Session {meeting} | RTTM diagnostic, overlap included, zero collar")
        print(f"Reference IDs in this interval: {len(ref)}")
    else:
        print(f"Session {meeting} | No reference RTTM, DER skipped")
    for name, track in tracks.items():
        ids = [s for _, s, w in transcripts[name].words if w.strip()]
        known = [s for s in ids if s != "UNK"]
        top = max((known.count(i) for i in set(known)), default=0)
        print(
            f"{name} | active IDs {track.any(0).sum()} | word IDs {len(set(known))} | "
            f"top share {pct(top, len(known))} | UNK {len(ids) - len(known)}/{len(ids)} | "
            f"active {pct(track.any(1).sum(), frames)} | p95 {np.percentile(times[name], 95):.1f} ms"
        )
        if ref is not None:
            e, total = der(ref, track)
            print(
                f"DER {pct(e.sum(), total)} | Miss {pct(e[0], total)} | FA {pct(e[1], total)} | Conf {pct(e[2], total)}"
            )
        if len(set(known)) <= 1 or top > 0.95 * len(known):
            print(f"CHECK {name}: few IDs or strong dominance. No forced splits.")
    print(f"Shared ASR p95 {np.percentile(times['asr'], 95):.1f} ms")
