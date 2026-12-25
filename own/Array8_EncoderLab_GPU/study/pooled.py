"""Pool using elapsed frames, keeping base, extension and development separate."""

from collections import defaultdict
import numpy as np
from .score import pct
from .data import B, RUN


def group(rows, keys):
    by = defaultdict(list)
    for row in rows:
        by[tuple(row[k] for k in keys)].append(row)
    for key, sub in by.items():
        yield dict(zip(keys, key)), sub


def pooled():
    for subset in ("base", "extension", "combined"):

        def selected(key):
            return [
                q
                for q in B[key]
                if q["role"] not in ("unscored", "development")
                and (subset == "combined" or q["subset"] == subset)
            ]

        for key, sub in group(selected("complement"), ["condition", "A", "B"]):
            n = sum(q["frames"] for q in sub)
            cols = ["both_correct", "A_only", "B_only", "both_wrong"]
            counts = [sum(round(q[k + "_s"] * 100) for q in sub) for k in cols]
            assert sum(counts) == n
            _, a, b, both = counts
            B["pooled_pairs"].append(
                dict(
                    subset=subset,
                    **key,
                    recordings=sum(q["frames"] > 0 for q in sub),
                    frames=n,
                    seconds=n / 100,
                    **{k + "_s": v / 100 for k, v in zip(cols, counts)},
                    **{k + "_pct": pct(v, n) for k, v in zip(cols, counts)},
                    B_given_A_wrong_pct=pct(b, b + both),
                    A_given_B_wrong_pct=pct(a, a + both),
                )
            )
        for key, sub in group(selected("conditions"), ["condition", "system"]):
            n = sum(q["frames"] for q in sub)
            t = sum(round(q["speaker_s"] * 100) for q in sub)
            loss = sum(q["error_frames"] for q in sub)
            wrong = sum(q["wrong_frames"] for q in sub)
            B["pooled_conditions"].append(
                dict(
                    subset=subset,
                    **key,
                    recordings=sum(q["frames"] > 0 for q in sub),
                    regions=sum(q["regions"] for q in sub),
                    seconds=n / 100,
                    speaker_s=t / 100,
                    der=pct(loss, t),
                    set_error_pct=pct(wrong, n),
                    error_s=loss / 100,
                    wrong_s=wrong / 100,
                )
            )
    for key, sub in group(B["latency"], ["part"]):
        t = np.concatenate(
            [np.load(RUN / q["session"] / "times.npz")[q["part"]] for q in sub]
        )
        B["latency_summary"].append(
            dict(
                **key,
                recordings=len(sub),
                chunks=len(t),
                p50_ms=np.median(t),
                p95_ms=np.percentile(t, 95),
                max_ms=t.max(),
                over=int((t > 240).sum()),
                over_pct=pct((t > 240).sum(), len(t)),
                rtf=t.mean() / 240,
                includes_asr=sub[0]["includes_asr"],
            )
        )


def paired():
    """Same-recording contrasts. Both exposure times must be positive."""
    contrasts = [
        ("short", "long"),
        ("switch", "other_single"),
        ("return", "other_return"),
        ("switch_lt2_samples", "switch_ge10_samples"),
    ]
    for key, rows in group(
        B["conditions"], ["session", "subset", "dataset", "role", "system"]
    ):
        if key["role"] == "development":
            continue
        by = {q["condition"]: (q["frames"], q["wrong_frames"]) for q in rows}
        for part, other in [("switch", "other_single"), ("return", "other_return")]:
            by[other] = tuple(x - y for x, y in zip(by["single"], by[part]))
        for a, b in contrasts:
            if a not in by or min(by[a][0], by[b][0]) == 0:
                continue
            v = [pct(by[k][1], by[k][0]) for k in (a, b)]
            B["paired_conditions"].append(
                dict(
                    **key,
                    condition=a,
                    comparator=b,
                    seconds=by[a][0] / 100,
                    comparator_s=by[b][0] / 100,
                    error_pct=v[0],
                    comparator_error_pct=v[1],
                    difference_pp=v[0] - v[1],
                )
            )
