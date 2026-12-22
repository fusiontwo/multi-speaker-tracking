"""Post-hoc diagnostics. No thresholds or oracle decisions in this file are deployment settings."""

import numpy as np, json, csv, sys
from evaluation.score import scenes, identity, mapped, ordered, RAW, OUT, reference


def paced_score():
    mask, y, _ = reference(272701, False)
    ref = np.zeros((len(mask), 9), bool)
    ref[mask] = y
    results = {}
    for name in ["nemo", "full", "m5", "efficient", "q8"]:
        d = np.load(RAW / f"paced_{name}.npz")
        assert np.array_equal(d["frame"].ravel(), np.arange(d["frame"].size))
        assert (d["frame"][:, 0] + 33 == d["input_through"]).all()
        for n in sorted({100, len(d["frame"])}):
            sl = d["frame"][:n].ravel() + 6000
            h = d["activity"][:n].reshape(-1, 8)
            v = ref[sl]
            p = identity(v, h)
            k = (v & mapped(v, h, p)).sum()
            results[f"{name}_{n}"] = dict(
                der=float((np.maximum(v.sum(1), h.sum(1)).sum() - k) / v.sum()),
                est=int(h.sum()),
                ref=int(v.sum()),
                tp=int(k),
                changes=int((d["activity"][:n] != (d["base"][:n] >= 0.5)).sum()),
            )
    (OUT / "paced_accuracy.json").write_text(json.dumps(results, indent=2))


def diagnostic(ds):
    acc = {}
    hist = []
    tally = {}
    for name, y, mask, pred, diag, index in scenes(ds):
        p = ordered(diag["p"], mask)
        h = p >= 0.5
        ab = identity(y, h)
        v = np.zeros_like(h)
        v[:, ab[1]] = y[:, ab[0]]
        has_prior = np.vstack(
            [np.zeros((1, h.shape[1]), bool), np.maximum.accumulate(h, axis=0)[:-1]]
        )
        missing = v & ~h
        correct = v & h
        k = y.sum(1)
        for label, select in [
            ("solo", (k == 1)[:, None]),
            ("overlap", (k >= 2)[:, None]),
            ("observed", has_prior),
            ("new", ~has_prior),
        ]:
            vals = p[missing & select]
            c = np.histogram(vals, [0, 0.001, 0.01, 0.1, 0.25, 0.36, 0.5])[0]
            hist.append([name, label, len(vals), *c])
        # False-speaker additions on correct slots, per 100 reference positives.
        # Restricted to inactive top candidate per step. Compare ID precision-recall at matched
        # false-addition budgets using interpolated summaries (post hoc only).
        for method in ["full", "attention", "efficient", "acoustic", "posterior"]:
            q = (
                ordered(diag["scores_" + method], mask).astype("f")
                if method != "posterior"
                else p
            )
            q = np.where(h, -1, q)
            j = q.argmax(1)
            score = q.max(1)
            truth = v[np.arange(len(v)), j]
            elig = score >= 0
            total = int(y.sum() - correct.sum())
            bucket = acc.setdefault(method, [np.zeros(4097), np.zeros(4097), 0, 0])
            for t in [0, 1]:
                bucket[t] += np.histogram(
                    score[(truth == t) & elig], np.arange(4098) / 4096
                )[0]
            bucket[2] += total
            bucket[3] += y.sum()
        for key in ["nemotron", "m5_13", "m6_13", "full", "efficient", "attention"]:
            offered = ordered(pred[key], mask) & ~h
            z = offered & v
            tally.setdefault(key, []).append(
                [
                    name,
                    int(z.sum()),
                    int((offered & ~v).sum()),
                    int((z & has_prior).sum()),
                    int((z & ~has_prior).sum()),
                    int((z & (k > 1)[:, None]).sum()),
                    int((z & (k == 1)[:, None]).sum()),
                ]
            )
    budget = {}
    for key, (fp, tp, n, r) in acc.items():
        f = np.r_[0.0, np.cumsum(fp[::-1])] / r
        recall = np.r_[0.0, np.cumsum(tp[::-1])] / max(n, 1)
        budget[key] = {
            str(a): float(np.interp(a, f, recall))
            for a in [0.005, 0.01, 0.02, 0.03, 0.05]
        }
    (OUT / f"{ds}_matched_fp.json").write_text(json.dumps(budget, indent=2))
    with (OUT / f"{ds}_miss_bins.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "condition",
                "n",
                "lt.001",
                "lt.01",
                "lt.10",
                "lt.25",
                "lt.36",
                "lt.50",
            ]
        )
        w.writerows(hist)
    with (OUT / f"{ds}_events.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "recording",
                "recover",
                "new_fp",
                "prior_slot",
                "unseen_slot",
                "overlap",
                "solo",
            ]
        )
        for k, rows in tally.items():
            w.writerows([[k] + row for row in rows])


if __name__ == "__main__":
    paced_score()
    for ds in sys.argv[1:]:
        diagnostic(ds)
