"""Score-only module. No imports from this file in streaming code."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def divide(a, b):
    return float(a / b) if b else None


def match(y, p):
    overlap = y.astype(float).T @ p
    a, b = linear_sum_assignment(-overlap)
    # An arbitrary zero-weight assignment is not evidence of identity.
    linked = overlap[a, b] > 0
    a, b = a[linked], b[linked]
    out = np.zeros_like(y)
    out[:, a] = p[:, b]
    return out, dict(zip(map(int, a), map(int, b)))


def events(mask):
    edge = np.diff(np.r_[0, mask.astype(int), 0])
    return list(
        zip(np.flatnonzero(edge == 1).tolist(), np.flatnonzero(edge == -1).tolist())
    )


def compare(y, base, p, level=None, *, selection=None, fixed_slots=None):
    """Fix the meeting-wide permutation before applying any diagnostic windows."""
    if fixed_slots is not None and (fixed_slots <= 0 or fixed_slots != p.shape[1]):
        raise ValueError("fixed speaker capacity mismatch")
    meeting_deficit = (
        max(0, int(y.any(0).sum()) - fixed_slots) if fixed_slots is not None else None
    )
    b, _ = match(y, base)
    h, links = match(y, p)
    original_y, original_h = y, h
    if selection is None:
        selection = np.ones(len(y), dtype=bool)
    if selection.dtype != bool or selection.shape != (len(y),):
        raise ValueError("invalid evaluation window mask")
    # Keep unselected time as silence to avoid joining disjoint events.
    y, h, b, base, p = (a & selection[:, None] for a in (y, h, b, base, p))
    n = y.sum(1)
    m = p.sum(1)
    hit = (y & h).sum(1)
    fa = int(np.maximum(m - n, 0).sum())
    miss = int(np.maximum(n - m, 0).sum())
    conf = int((np.minimum(n, m) - hit).sum())
    missing = y & ~b
    kept = y & b

    def stat(mask):
        return dict(frames=int(mask.sum()), events=len(events(mask)))

    types = {
        "one_of_two": (n == 2) & (m == 1) & (hit == 1),
        "all_missed": (n > 0) & (m == 0),
        "confusion": np.minimum(n, m) > hit,
        "capacity": n > (fixed_slots if fixed_slots is not None else 8),
        "unassigned_when_over_capacity": (
            y[:, [i for i in range(y.shape[1]) if i not in links]].any(1)
            & bool(meeting_deficit)
        ),
        "one_plus_wrong": (n == 2) & (m >= 2) & (hit == 1),
    }
    tracks = []
    for i in range(y.shape[1]):
        spans = events(original_y[:, i])
        first_hit = np.flatnonzero(original_y[:, i] & original_h[:, i])
        tracks.append(
            dict(
                ref=i,
                hyp=links.get(i),
                seconds=float(y[:, i].sum() / 100),
                recall=divide((y[:, i] & h[:, i]).sum(), y[:, i].sum()),
                unmapped=i not in links,
                turns=[
                    dict(
                        start=lo,
                        end=hi,
                        short=hi - lo < 25,
                        return_missed=bool(
                            first_hit.size
                            and first_hit[0] < lo
                            and not original_h[lo:hi, i].any()
                        ),
                        missed=not original_h[lo:hi, i].any(),
                    )
                    for lo, hi in spans
                    if selection[lo:hi].any()
                ],
            )
        )
    gaps = {}
    if level is not None:
        pair = (n == 2) & np.all(np.where(y, level > 0, True), 1)
        ii = np.flatnonzero(pair)
        values = np.where(y, level, 0)[ii]
        weak = np.argsort(values, axis=1)[:, -2]
        gap = 10 * np.log10(values.max(1) / values[np.arange(len(ii)), weak])
        for lo, hi in zip([0, 6, 12, 18, 24], [6, 12, 18, 24, np.inf]):
            q = (gap >= lo) & (gap < hi)
            gaps[str(lo)] = dict(
                count=int(q.sum()), weak_recall=divide(h[ii[q], weak[q]].sum(), q.sum())
            )
    paired_counts = {name: stat(mask) for name, mask in types.items()}
    # A continuing class with a different missed speaker starts a different event.
    paired_counts["one_of_two"]["events"] = sum(
        len(events(types["one_of_two"] & y[:, i] & ~h[:, i])) for i in range(y.shape[1])
    )
    return dict(
        frames=int(selection.sum()),
        reference=int(n.sum()),
        capacity_deficit=meeting_deficit,
        lost_speakers=int(((y.sum(0) > 0) & ((y & h).sum(0) == 0)).sum()),
        macro_recall=float(
            np.mean([t["recall"] for t in tracks if t["recall"] is not None])
        )
        if n.sum()
        else None,
        overlap_frames=int((n >= 2).sum()),
        DER=divide(miss + fa + conf, n.sum()),
        miss_frames=miss,
        fa_frames=fa,
        confusion_frames=conf,
        fa_seconds=fa / 100,
        additional_fa_seconds=float(
            np.maximum(0, m - n - np.maximum(0, base.sum(1) - n)).sum() / 100
        ),
        new_active_ids=max(0, int(p.any(0).sum() - base.any(0).sum())),
        extra_ids=max(0, int(p.any(0).sum() - y.any(0).sum())),
        recovery=divide((missing & h).sum(), missing.sum()),
        damage=divide((kept & ~h).sum(), kept.sum()),
        M=int(missing.sum()),
        K=int(kept.sum()),
        tracks=tracks,
        events=paired_counts,
        level=gaps or "unknown",
    )


def average_precision(target, scores):
    """Tie-aware non-interpolated AP on an explicit observation grid."""
    if len(target) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("misaligned detection scores")
    if not np.any(target):
        return None
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.diff(scores[order]) != 0, True]
    tp = np.cumsum(target[order])[ends]
    precision = tp / np.arange(1, len(order) + 1)[ends]
    return divide(np.diff(np.r_[0, tp]) @ precision, target.sum())


def detection_metrics(missed, mask, scores):
    """Use original recording time for pooling even when the evaluation mask starts mid-hop."""
    indices = np.flatnonzero(mask)
    if len(indices) != len(missed) or len(scores) != (len(mask) + 7) // 8:
        raise ValueError("unaligned 80 ms detector grid")
    buckets = indices // 8
    target = np.zeros(len(scores), bool)
    np.logical_or.at(target, buckets, missed)
    observed = np.unique(buckets)
    return dict(
        miss_ap=average_precision(missed, scores[buckets]),
        miss_ap_80ms=average_precision(target[observed], scores[observed]),
        detector_steps=int(len(observed)),
        positive_steps=int(target.sum()),
    )


def sisdr(x, y):
    if len(y) < 160:
        return None
    x = x.astype("d")
    y = y.astype("d")
    x -= x.mean()
    y -= y.mean()
    if y @ y < 1e-10:
        return None
    proj = y * ((x @ y) / (y @ y))
    return float(
        np.clip(
            10 * np.log10((proj @ proj + 1e-16) / ((x - proj) @ (x - proj) + 1e-10)),
            -60,
            60,
        )
    )


def waveform(x, y, mixture, interference):
    if y is None:
        return None
    score = sisdr(x, y)
    if score is None:
        return None
    return dict(
        sisdr=score,
        sisdri=score - sisdr(mixture, y),
        leakage=float(
            (x @ interference) ** 2 / (1e-12 + (x @ x) * (interference @ interference))
        ),
        level_db=float(10 * np.log10((x @ x + 1e-12) / (y @ y + 1e-12))),
    )


def audible_frames(wave):
    return (
        np.mean(np.pad(wave, (0, -len(wave) % 160)).reshape(-1, 160) ** 2, axis=1)
        > 1e-10
    )


def recovered_waveform(q, criteria):
    return bool(
        q
        and q["sisdr"] > 0
        and q["sisdri"] > 0
        and q["leakage"] < criteria.max_leakage
        and abs(q["level_db"]) <= criteria.max_level_error_db
    )


def deletions(ref, hyp):
    # Minimum edit distance, tie-break by fewer deletions.
    prev = [(j, 0) for j in range(len(hyp) + 1)]
    for i, w in enumerate(ref, 1):
        row = [(i, i)]
        for j, v in enumerate(hyp, 1):
            row.append(
                min(
                    (prev[j - 1][0] + int(w != v), prev[j - 1][1]),
                    (prev[j][0] + 1, prev[j][1] + 1),
                    (row[-1][0] + 1, row[-1][1]),
                )
            )
        prev = row
    return prev[-1][1]


def latency(rows):
    if not rows or rows[0]["clock"] != "paced":
        return None
    ms = np.array([(row["commit_ns"] - row["arrival_ns"]) / 1e6 for row in rows])
    return dict(
        percentiles=np.percentile(ms, [50, 95, 99, 100]).tolist(),
        last_sample_percentiles=np.percentile(
            ms - np.array([(r["end"] - r["start"] - 1) / 16 for r in rows]),
            [50, 95, 99, 100],
        ).tolist(),
        deadline_misses=sum(r["commit_ns"] > r["deadline_ns"] for r in rows),
        s0_late=sum(
            r["stages"].get("s0", r["ready_ns"]) > r["deadline_ns"] for r in rows
        ),
        expired=sum(r["reason"] == "expired" for r in rows),
        violations={str(t): int((ms > t).sum()) for t in (350, 400, 500)},
    )


def split_check(rows):
    groups = {}
    for split, origin, start, end in rows:
        if end <= start:
            raise ValueError("empty interval")
        for s, lo, hi in groups.setdefault(origin, []):
            if s != split and lo < end and start < hi:
                raise ValueError(f"leakage {origin}")
        groups[origin].append((split, start, end))


def windows222(starts, frame_count):
    """Post-hoc sample clock join. Union prevents overlapping windows counting twice."""
    mask = np.zeros(frame_count, bool)
    for start in starts:
        mask[
            max(0, (start - 80 + 159) // 160) : max(0, (start + 3552 - 80 + 159) // 160)
        ] = True
    return mask
