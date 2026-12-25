"""Score like-for-like cosine trials separately from the three online decoders."""

import csv
import json
from itertools import combinations

import numpy as np
from scipy.stats import rankdata
from tools.evaluate import reference, der
from tools.paths import ROOT

RUN = ROOT / "logs/phase_only"
OUT = RUN / "analysis"
OLD = ROOT / "logs/analysis/audit_20261225"
BRANCHES = ("spatial", "acoustic", "context")


def read(f):
    with f.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(file, rows):
    if not rows:
        return
    with (OUT / file).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def auc(positive, negative):
    m, n = len(positive), len(negative)
    if min(m, n) == 0:
        return np.nan
    ranks = rankdata(np.r_[positive, negative])
    return (ranks[:m].sum() - m * (m + 1) / 2) / (m * n)


def clean_indices(ref, maximum=128):
    """Fixed 240 ms regions with exactly one continuous reference speaker."""
    n = ref.shape[1] // 24
    solo = (ref.sum(0).reshape(n, 24) == 1).all(1)
    indices = []
    for row in ref.reshape(len(ref), n, 24):
        v = np.flatnonzero(row.all(1) & solo)
        if len(v) > maximum:
            v = v[np.linspace(0, len(v) - 1, maximum, dtype=int)]
        indices.append(v)
    return indices


def probe(s, ref, labels, vectors, gap_chunks=10):
    # Same-/different-speaker trials are matched by speaker pair. Equal
    # weighting within each pair, then equal weighting across pairs.
    per_speaker = clean_indices(ref)
    ix = np.concatenate(per_speaker)
    split = np.cumsum([0] + list(map(len, per_speaker)))
    if not len(ix):
        return []
    pair_rows = []
    for branch, feat in vectors.items():
        assert len(feat) * 24 == ref.shape[1] and np.isfinite(feat).all()
        x = feat[ix].astype(float)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        gram = x @ x.T
        pos = []
        for i, v in enumerate(per_speaker):
            sl = slice(split[i], split[i + 1])
            pos.append(gram[sl, sl][v[:, None] - v[None, :] >= gap_chunks])
        for i, j in combinations(range(len(labels)), 2):
            a, b = per_speaker[i], per_speaker[j]
            neg = gram[split[i] : split[i + 1], split[j] : split[j + 1]][
                abs(a[:, None] - b[None, :]) >= gap_chunks
            ]
            if min(len(pos[i]), len(pos[j]), len(neg)) == 0:
                continue
            score = (auc(pos[i], neg) + auc(pos[j], neg)) / 2
            pair_rows.append(
                dict(
                    session=s,
                    branch=branch,
                    speaker_a=labels[i],
                    speaker_b=labels[j],
                    same_a=len(pos[i]),
                    same_b=len(pos[j]),
                    different=len(neg),
                    auc=round(float(score), 7),
                )
            )
    return pair_rows


def errors(ref, hyp):
    e, t = der(ref, hyp)
    overlap = ref.sum(0) > 1
    both = hyp.sum(1) > 1
    a = ref.sum(0) == 1
    return dict(
        der_pct=100 * e.sum() / t,
        miss_pct=100 * e[0] / t,
        fa_pct=100 * e[1] / t,
        conf_pct=100 * e[2] / t,
        single_silent_pct=100 * (a & ~hyp.any(1)).sum() / a.sum(),
        overlap_recall_pct=100 * (both & overlap).sum() / overlap.sum()
        if overlap.any()
        else None,
        reference_overlap_s=overlap.sum() / 100,
        pred_overlap_s=both.sum() / 100,
    )


def compare_windows(s, ref, hyp, resets):
    marks = sorted({0, len(hyp), *(k * 24 for k in resets)})
    for kind, edges in (
        ("session", [0, len(hyp)]),
        ("context_reset", marks),
        ("60s", [*range(0, len(hyp), 6000), len(hyp)]),
    ):
        e = sum(der(ref[:, a:b], hyp[a:b])[0] for a, b in zip(edges, edges[1:]))
        yield dict(
            session=s,
            mapping=kind,
            n_windows=len(edges) - 1,
            der_pct=e.sum() * 100 / ref.sum(),
        )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, pairs, summary, windows, native, ablation = [], [], [], [], [], []
    stability = []
    baseline = read(OLD / "metrics.csv") if (OLD / "metrics.csv").exists() else []
    for path in sorted(RUN.glob("*/run.json")):
        d = path.parent
        s = d.name
        meta = json.loads(path.read_text())
        n = meta["chunks"]
        words = read(d / "words.csv")
        activity = np.load(d / "activity.npz")
        rep = np.load(d / "representations.npz")
        ref = None
        if meta["reference"]:
            rttm = ROOT / "data" / meta["dataset"] / (s + ".rttm")
            ref = reference(rttm, 0, 24 * n)
            labels = list(
                dict.fromkeys(r.split()[7] for r in rttm.read_text().splitlines())
            )
            assert len(labels) == len(ref)
        control_path = RUN / "controls" / (s + ".npz")
        ctrl = np.load(control_path) if control_path.exists() else None
        if ctrl is not None:
            assert abs(ctrl["original_first"] - rep["spatial"][:1]).max() < 1e-4
            assert ctrl["scores"].shape == (n, 24, 8)
        for k in BRANCHES:
            h = activity[k]
            ids = [w[k] for w in words]
            assert h.shape == (24 * n, 24) and len(rep[k]) == n
            a = dict(
                session=s,
                branch=k,
                seconds=round(n * 0.24, 2),
                channels=len(meta["xyz_m"]),
                ref_speakers=len(ref) if ref is not None else None,
                words=len(ids),
                unk=ids.count("UNK"),
                word_ids=len(set(ids) - {"UNK"}),
                active_ids=h.any(0).sum(),
                id_changes=sum(
                    i != j and "UNK" not in (i, j) for i, j in zip(ids, ids[1:])
                ),
            )
            if ref is not None:
                a.update(errors(ref, h))
                if k == "context":
                    windows.extend(
                        compare_windows(s, ref, h, meta["context_reset_after_chunks"])
                    )
            rows.append(a)
            before = next(
                (r for r in baseline if r["session"] == s and r["branch"] == k), None
            )
            if before:
                oldmask = np.load(OLD / f"{s}_activity.npz")[k]
                same = (d / f"{k}_log.csv").read_bytes() == (
                    ROOT / "logs" / s / f"{k}_log.csv"
                ).read_bytes()
                assert np.array_equal(oldmask.any(1), h.any(1))
                if k != "spatial":
                    assert np.array_equal(oldmask, h) and same
                ablation.append(
                    dict(
                        session=s,
                        branch=k,
                        old_der_pct=before["der_pct"],
                        new_der_pct=a.get("der_pct"),
                        old_word_ids=before["word_ids"],
                        new_word_ids=a["word_ids"],
                        same_csv=same,
                        same_activity_support=True,
                    )
                )
        if ref is None:
            continue
        vectors = dict(
            spatial=rep["spatial"],
            acoustic_history=rep["acoustic"],
            context_reset=rep["context"],
        )
        if ctrl is not None:
            vectors.update({k: ctrl[k] for k in ("aligned", "acoustic", "context")})
            native.append(
                dict(session=s, **errors(ref, ctrl["scores"].reshape(-1, 8) >= 0.5))
            )
        results = probe(s, ref, labels, vectors)
        pairs.extend(results)
        far_results = probe(
            s,
            ref,
            labels,
            {k: v for k, v in vectors.items() if k in BRANCHES},
            gap_chunks=250,
        )
        for key in BRANCHES:
            eligible = [q for q in far_results if q["branch"] == key]
            if eligible:
                stability.append(
                    dict(
                        session=s,
                        branch=key,
                        min_gap_s=60,
                        dyads=len(eligible),
                        mean_auc=np.mean([q["auc"] for q in eligible]),
                    )
                )
        for name in vectors:
            scores = [v["auc"] for v in results if v["branch"] == name]
            if scores:
                summary.append(
                    dict(
                        session=s,
                        branch=name,
                        dyads=len(scores),
                        n_chunks=sum(map(len, clean_indices(ref))),
                        mean_auc=np.mean(scores),
                        median_auc=np.median(scores),
                        min_auc=min(scores),
                        max_auc=max(scores),
                    )
                )
        print(
            s,
            [
                (v["branch"], round(v["mean_auc"], 3))
                for v in summary
                if v["session"] == s
            ],
        )
    for file, table in (
        ("metrics.csv", rows),
        ("auc_gap60.csv", stability),
        ("pair_auc.csv", pairs),
        ("auc.csv", summary),
        ("context_mapping.csv", windows),
        ("native_context_der.csv", native),
        ("ablation.csv", ablation),
    ):
        save(file, table)


if __name__ == "__main__":
    main()
