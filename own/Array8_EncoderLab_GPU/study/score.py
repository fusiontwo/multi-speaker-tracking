"""Frame scoring. Matrix convention [frame, speaker], half-open UEM [0,T)."""

from decimal import Decimal, ROUND_CEILING
from itertools import combinations
import numpy as np
from scipy.optimize import linear_sum_assignment


def pct(x, n):
    return 100 * float(x) / n if n else None


def edges(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def raster(path, n):
    if not path or not path.exists():
        return [], None
    by = {}

    def index(t):
        return min(
            n,
            max(
                0,
                int(
                    (t * 100 - Decimal(".5")).to_integral_value(rounding=ROUND_CEILING)
                ),
            ),
        )

    for line in path.read_text().splitlines():
        t = line.split()
        assert t[0] == "SPEAKER" and t[1] == path.stem and t[2] == "1"
        a, d = map(Decimal, t[3:5])
        x, y = index(a), index(a + d)
        if x < y:
            by.setdefault(t[7], np.zeros(n, bool))[x:y] = True
    return (list(by), np.column_stack(list(by.values()))) if by else ([], None)


def mapping(r, h):
    # Sum intersections via interval prefix counts, independent of old matrix product.
    cs = np.vstack(
        [np.zeros(h.shape[1], np.int32), np.cumsum(h, axis=0, dtype=np.int32)]
    )
    hit = []
    for col in r.T:
        a, b = edges(col).T
        hit.append((cs[b] - cs[a]).sum(0))
    hit = np.array(hit)
    i, j = linear_sum_assignment(-hit)
    matched = {a: b for a, b in zip(i, j) if hit[a, b]}
    union = r.sum(0)[:, None] + cs[-1] - hit
    iou = hit / union
    jer = 100 * (1 - iou[linear_sum_assignment(-iou)].sum() / len(r.T))
    return matched, hit, jer


def switches(mask):
    ix = np.flatnonzero(mask.sum(1) == 1)
    if len(ix) == 0:
        return ix
    return ix[1:][np.diff(mask[ix].argmax(1)) != 0]


def boundary(a, b, tol=50):
    p = q = hits = 0
    while p < len(a) and q < len(b):
        if a[p] + tol < b[q]:
            p += 1
        elif b[q] + tol < a[p]:
            q += 1
        else:
            hits += 1
            p += 1
            q += 1
    return dict(
        ref_changes=len(a),
        pred_changes=len(b),
        matched_changes=hits,
        tolerance_s=tol / 100,
        boundary_f1_pct=pct(2 * hits, len(a) + len(b)),
    )


def returns(col):
    spans = edges(col)
    return [(b, c) for (_, b), (c, _) in zip(spans, spans[1:]) if c - b >= 6000]


def conditions(r):
    count = r.sum(1)
    masks = dict(single=count == 1, overlap=count > 1, silence=count == 0)
    for name in ["short", "long", "switch", "return"]:
        masks[name] = np.zeros(len(r), bool)
    for col in r.T:
        for a, b in edges(col):
            masks["short" if b - a <= 100 else "long"][a:b] = True
        for _, c in returns(col):
            masks["return"][c : c + 100] |= col[c : c + 100]
    for a in switches(r):
        masks["switch"][a : a + 100] |= r[a : a + 100, r[a].argmax()]
    for k in ("short", "long", "switch", "return"):
        masks[k] &= count == 1
    return masks


def evaluate(r, h):
    match, hit, jer = mapping(r, h)
    x, y = r.sum(1), h.sum(1)
    ok = np.zeros(len(r), int)
    recalls = []
    for i, col in enumerate(r.T):
        a = col & h[:, match[i]] if i in match else np.zeros(len(col), bool)
        ok += a
        recalls.append(pct(a.sum(), col.sum()))
    miss = (x - y).clip(min=0)
    fa = (y - x).clip(min=0)
    confusion = np.minimum(x - ok, y - ok)
    loss = miss + fa + confusion
    assert np.array_equal(loss, np.maximum(x, y) - ok)
    exact = loss == 0
    t = x.sum()

    def part(m):
        return pct(loss[m].sum(), x[m].sum())

    score = dict(
        ref_ids=r.shape[1],
        pred_ids=h.any(0).sum(),
        speaker_frames=t,
        error_frames=loss.sum(),
        der=pct(loss.sum(), t),
        miss=pct(miss.sum(), t),
        fa=pct(fa.sum(), t),
        confusion=pct(confusion.sum(), t),
        jer=jer,
        single_der=part(x == 1),
        overlap_der=part(x > 1),
        silence_fa_s=fa[x == 0].sum() / 100,
    )
    tp = ((x > 1) & (y > 1)).sum()
    a, b = (x > 1).sum(), (y > 1).sum()
    keep = total = 0
    for i, col in enumerate(r.T):
        for end, start in returns(col):
            total += 1
            pre = h[max(0, end - 100) : end][col[max(0, end - 100) : end]].sum(0)
            post = h[start : start + 100][col[start : start + 100]].sum(0)
            keep += int(
                pre.max() > 0 and post.max() > 0 and pre.argmax() == post.argmax()
            )
    solo = r & (x == 1)[:, None]
    # Avoid counting unrelated co-speakers in split/merge diagnostics.
    links = solo.T.astype("f") @ h.astype("f") >= 24
    diag = dict(
        overlap_tp=tp,
        ref_overlap_frames=a,
        pred_overlap_frames=b,
        precision_pct=pct(tp, b),
        recall_pct=pct(tp, a),
        f1_pct=pct(2 * tp, a + b),
        overlap_set_pct=pct(exact[x > 1].sum(), a),
        worst_recall_pct=min(recalls),
        split_refs=(links.sum(1) > 1).sum(),
        merged_ids=(links.sum(0) > 1).sum(),
        top_id_pct=pct(h.sum(0).max(), y.sum()),
        returns=total,
        same_id=keep,
        retained_pct=pct(keep, total),
        **boundary(switches(r), switches(h)),
    )
    return score, diag, exact, loss, match, recalls


def pairs(exact, masks):
    for k, m in masks.items():
        n = m.sum()
        for a, b in combinations(exact, 2):
            x, y = exact[a][m], exact[b][m]
            data = dict(condition=k, A=a, B=b, frames=n, seconds=n / 100)
            for key, mask in zip(
                ["both_correct", "A_only", "B_only", "both_wrong"],
                [x & y, x & ~y, ~x & y, ~x & ~y],
            ):
                data[key + "_s"] = mask.sum() / 100
                data[key + "_pct"] = pct(mask.sum(), n)
            yield dict(
                **data,
                B_given_A_wrong_pct=pct((~x & y).sum(), (~x).sum()),
                A_given_B_wrong_pct=pct((x & ~y).sum(), (~y).sum()),
            )
