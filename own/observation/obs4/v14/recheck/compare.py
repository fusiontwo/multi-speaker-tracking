"""Cross-check independently counted rows against published tabulations, paired micro bootstrap."""

from recount import np, csv, OUT, BASE, write
import itertools
from collections import defaultdict


def read(f):
    with f.open() as h:
        return list(csv.DictReader(h))


def metrics(v):
    return dict(
        DER=100 * v["err"] / v["ref"],
        Miss=100 * v["miss"] / v["ref"],
        FA=100 * v["fa"] / v["ref"],
        Conf=100 * v["conf"] / v["ref"],
        OverlapDER=100 * v["ov_err"] / v["ov_ref"],
        Recovery=100 * v["recovered"] / v["missed"],
        Damage=100 * v["damage"] / v["correct"],
        SetDamage=100 * v["spoiled"] / v["exact"],
        Net=100 * v["net"] / v["ref"],
        Second=100 * v["rescued"] / v["strict"],
    )


def main():
    rows = read(OUT / "rows.csv")
    audit = read(OUT / "audit.csv")
    measures = list(rows[0])[6:]
    summary = []
    ci = []
    errors = []
    checks = 0
    for job, ver in [("ov30", "v14")]:
        source = BASE / ver / "results" / job
        prior = {(r["id"], r["model"]): r for r in read(source / "paired.csv")}
        calc = [r for r in rows if r["job"] == job and r["ver"] == ver]
        info = [r for r in audit if r["job"] == job and r["ver"] == ver]
        print(job, ver, {k: sum(int(r[k]) for r in info) for k in list(info[0])[4:]})
        values = defaultdict(dict)
        for r in calc:
            if r["timing"] == "float":
                other = prior[r["id"], r["model"]]
                for key in measures:
                    checks += 1
                    if int(r[key]) != int(other[key]):
                        errors.append(
                            dict(
                                job=job,
                                ver=ver,
                                id=r["id"],
                                model=r["model"],
                                field=key,
                                recount=r[key],
                                main=other[key],
                            )
                        )
            values[r["timing"], r["model"]][r["id"]] = np.array(
                [int(r[k]) for k in measures]
            )
        for (tm, m), tab in values.items():
            assert len(tab) == len(info)
            total = dict(zip(measures, np.stack(list(tab.values())).sum(0)))
            met = metrics(total)
            summary.append(dict(job=job, ver=ver, timing=tm, model=m, **met, **total))
            if (
                m
                in (
                    "route",
                    "nemotron",
                    "A",
                    "tuned",
                    "v13",
                    "reserve",
                    "acoustic_reserve",
                    "v13_same",
                )
                and tm == "float"
            ):
                print(m, " ".join(f"{k}={v:.5f}" for k, v in met.items()))
        for unit in ["id", "room"] if job == "primary" else ["id"]:
            groups = sorted({r[unit] for r in info})
            membership = np.array([[r[unit] == g for r in info] for g in groups], int)
            n = len(groups)
            draw = np.random.default_rng(50219).integers(0, n, (5000, n))

            def stat(m):
                tab = values["float", m]
                return membership @ np.stack([tab[r["id"]] for r in info])

            for treatment, control in [
                ("route", "nemotron"),
                ("route", "A"),
                ("A", "nemotron"),
                ("route", "attn"),
                ("route42", "fixed42"),
                ("route73", "fixed73"),
                ("route", "v13"),
                ("route", "v13_same"),
                ("route", "unchanged_policy"),
                ("route", "acoustic_reserve"),
                ("route", "tuned"),
                ("route42", "v1342"),
                ("route73", "v1373"),
                ("A", "v13"),
                ("v13", "nemotron"),
                ("route", "silence_only"),
                ("route", "multiple_only"),
            ]:
                delta = stat(treatment) - stat(control)
                denominator = stat(control)
                for measure, denom in [
                    ("err", "ref"),
                    ("ov_err", "ov_ref"),
                    ("net", "ref"),
                    ("recovered", "missed"),
                    ("spoiled", "exact"),
                    ("miss", "ref"),
                    ("fa", "ref"),
                    ("fp", "ref"),
                ]:
                    x = delta[:, measures.index(measure)]
                    d = denominator[:, measures.index(denom)]
                    vals = 100 * x[draw].sum(1) / np.maximum(1, d[draw].sum(1))
                    lo, hi = np.quantile(vals, [0.025, 0.975])
                    est = 100 * x.sum() / d.sum()
                    sign = np.array(list(itertools.product((-1, 1), repeat=n)))
                    test = np.mean(abs(sign @ x) >= abs(x.sum()))
                    ci.append(
                        dict(
                            job=job,
                            ver=ver,
                            unit=unit,
                            n=n,
                            treat=treatment,
                            control=control,
                            measure=measure,
                            pp=est,
                            lo=lo,
                            hi=hi,
                            positive=(x > 0).sum(),
                            negative=(x < 0).sum(),
                            ties=(x == 0).sum(),
                            signflip_p=test,
                        )
                    )
                    if (
                        treatment == "route"
                        and measure == "err"
                        and control in ("nemotron", "A", "v13")
                    ):
                        print(
                            unit,
                            control,
                            "%.5f [%.5f, %.5f]" % (est, lo, hi),
                            "positive",
                            (x > 0).sum(),
                            "negative",
                            (x < 0).sum(),
                        )
    print("checked", checks, "errors", len(errors))
    write("summary.csv", summary)
    write("bootstrap.csv", ci)
    if errors:
        write("discrepancies.csv", errors)
        raise ValueError(errors[0])


if __name__ == "__main__":
    main()
