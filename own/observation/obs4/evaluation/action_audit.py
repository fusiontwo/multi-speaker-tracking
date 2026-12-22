"""Test action ranking when it matters. Scores use fixed alignment and no post-test decision rule."""

from evaluation.score import scenes, ordered, identity, OUT, RAW
import csv, numpy as np


def audit(ds):
    rows = []
    for name, y, mask, pred, d, _ in scenes(ds):
        base = ordered(pred["nemotron"], mask)
        a, b, _ = identity(y, base)
        target = np.zeros_like(base)
        target[:, b] = y[:, a]
        exact = (base.sum(1) == y.sum(1)) & ((base & target).sum(1) == y.sum(1))
        idx = np.flatnonzero(mask) // 24
        good = np.bincount(idx, minlength=len(d["p"])) == 24

        def payoff(h):
            added = h & ~base
            hit = (added & target).any(1)
            wrong = (added & ~target).any(1)
            extra = added.any(1) & (base.sum(1) >= y.sum(1))
            net = hit.astype(float) - extra - 0.25 * (exact & wrong) - 0.12 * wrong
            return np.bincount(idx, weights=net, minlength=len(good)) / 24

        pay = np.stack(
            [payoff(ordered(pred[f"fixed_action{j}"], mask)) for j in range(4)], 1
        )
        for key in ["m5_13", "robust_13", "average_13"] if ds == "ali" else ["m5_13"]:
            if key == "m5_13":
                u = d["utility"]
                act = d["m5_13_a"]
            else:
                with np.load(RAW / f"robust_{name}.npz") as pack:
                    values = pack[key + "_u"]
                    act = pack[key + "_a"]
                    u = values.min(1) if key == "robust_13" else values.mean(1)
            decision = u.argmax(1)
            actual = pay[np.arange(len(good)), decision]
            service = act >= 0
            observed = payoff(ordered(pred[key], mask))
            np.testing.assert_allclose(
                np.where(service, actual, 0), observed, atol=1e-7
            )
            for scope, sel in [("all", good), ("served", good & service)]:

                def count(cond):
                    return int((sel & cond).sum())

                gold = pay.max(1)
                delta = actual - pay[:, 2]
                nontrivial = np.ptp(pay, axis=1) > 1e-7
                rows.append(
                    dict(
                        dataset=ds,
                        model=key,
                        recording=name,
                        scope=scope,
                        blocks=int(sel.sum()),
                        distinct=count(nontrivial),
                        wins=count(delta > 1e-7),
                        losses=count(delta < -1e-7),
                        top=count(nontrivial & (abs(actual - gold) < 1e-7)),
                        fixed=float(pay[sel, 2].sum()),
                        selected=float(actual[sel].sum()),
                        oracle=float(gold[sel].sum()),
                        estimated=float(u.max(1)[sel].sum()),
                    )
                )
    return rows


if __name__ == "__main__":
    result = []
    for ds in ("confirm", "stress", "prefix", "middle", "N01", "N11", "ali"):
        rows = audit(ds)
        result += rows
        for method in sorted(set(r["model"] for r in rows)):
            subset = [
                r for r in rows if r["scope"] == "served" and r["model"] == method
            ]
            counts = {
                k: sum(r[k] for r in subset)
                for k in subset[0]
                if k not in ("dataset", "model", "recording", "scope")
            }
            print(ds, method, counts)
    with (OUT / "action_audit.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
