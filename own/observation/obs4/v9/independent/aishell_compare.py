"""Recheck saved row totals and sensitivity to paired resampling unit."""

import csv, numpy as np
from aishell import OUT, AGG, report, dump


def numeric(name, skip):
    with (OUT / name).open() as f:
        return [
            {k: (v if k in skip else int(v)) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def main():
    rows = numeric("aishell_paired.csv", {"recording", "model", "timing"})
    meta = numeric("aishell_recordings.csv", {"recording", "room"})
    report(rows, meta)
    rng = np.random.default_rng(176)
    output = []
    for unit in ("recording", "room"):
        groups = sorted({m[unit] for m in meta})
        group = {m["recording"]: groups.index(m[unit]) for m in meta}
        n = len(groups)
        idx = rng.integers(n, size=(10000, n))
        for ctl in ("nemotron", "best_fixed_same_gate", "same_groupB"):

            def agg(key, model):
                res = np.zeros(n)
                for d in rows:
                    if d["model"] == model and d["timing"] == "float":
                        res[group[d["recording"]]] += d[key]
                return res

            for top, den in [
                ("err", "ref"),
                ("ov_err", "ov_ref"),
                ("recover", "missed"),
                ("spoiled", "exact"),
                ("second_id", "strict"),
            ]:
                delta = agg(top, "m5_13") - agg(top, ctl)
                base = agg(den, ctl)
                assert np.array_equal(base, agg(den, "m5_13"))
                stat = 100 * delta[idx].sum(1) / base[idx].sum(1)
                lo, hi = np.percentile(stat, [2.5, 97.5])
                output.append(
                    dict(
                        unit=unit,
                        n=n,
                        control=ctl,
                        metric=top,
                        pp=100 * delta.sum() / base.sum(),
                        lo=lo,
                        hi=hi,
                        pos=int((delta > 0).sum()),
                        neg=int((delta < 0).sum()),
                    )
                )
    dump("aishell_bootstrap.csv", output)
    for d in output:
        if d["metric"] == "err":
            print(d)


if __name__ == "__main__":
    main()
