"""Micro ratios, paired resampling at the scene and recording levels."""

from evaluation.score import OUT
import csv, sys, numpy as np, json
from collections import defaultdict


def aggregate(ds):
    rows = list(csv.DictReader((OUT / f"{ds}_paired.csv").open()))
    names = list(dict.fromkeys(r["model"] for r in rows))
    ids = list(dict.fromkeys(r["recording"] for r in rows))
    lookup = {(r["model"], r["recording"]): r for r in rows}
    keys = list(rows[0])[3:]
    mats = {
        m: np.array([[float(lookup[m, id][k]) for k in keys] for id in ids])
        for m in names
    }

    def div(a, b):
        return a / b if b > 0 else None

    spks = defaultdict(list)
    for r in csv.DictReader((OUT / f"{ds}_speakers.csv").open()):
        spks[r["model"]].append(float(r["recall"]))
    metrics = {}
    for m in names:
        a = mats[m]
        t = a.sum(0)
        d = dict(zip(keys, t))
        d["records"] = len(ids)
        for s in ["frames", "ref", "ov_frames", "recover", "damage", "fp", "net"]:
            d[s + "_s"] = d[s] / 100
        for label, num, den in [
            ("DER", "err", "ref"),
            ("Miss", "miss", "ref"),
            ("FA", "fa", "ref"),
            ("Conf", "conf", "ref"),
            ("OVDER", "ov_err", "ov_ref"),
            ("NonOVDER", "single_err", "single_ref"),
            ("JER", "jer", "spk"),
            ("Precision", "hit", "pred"),
            ("Recall", "hit", "ref"),
            ("Recovery", "recover", "missed"),
            ("Damage", "damage", "base_hit"),
            ("Net", "net", "ref"),
            ("FP_Rate", "fp", "ref"),
            ("SetDamage", "spoiled", "exact"),
            ("Weak", "weak_hit", "weak"),
            ("WeakPrecision", "weak_hit", "weak_pred"),
            ("Weak6", "weak6hit", "weak6"),
            ("Both", "both", "dual"),
            ("OverlapRecall", "ov_correct", "ov_ref"),
            ("CountMAE", "count_err", "frames"),
            ("PreviouslySeen", "seenrec", "seen"),
            ("PreviouslyUnseen", "newrec", "new"),
            ("Under10s", "lowhit", "lowtime"),
            ("Macro", "macro", "spk"),
            ("LostFraction", "lost", "spk"),
        ]:
            d[label] = div(d[num], d[den])
        d["F1"] = div(2 * d["hit"], d["ref"] + d["pred"])
        d["WeakF1"] = div(2 * d["weak_hit"], d["weak"] + d["weak_pred"])
        d["Worst"] = a[:, keys.index("worst")].min()
        d["Bottom10"] = (
            np.mean(sorted(spks[m])[: int(np.ceil(0.1 * len(spks[m])))])
            if spks[m]
            else None
        )
        metrics[m] = d
    rng = np.random.default_rng(411)
    paired = []
    clusters = [("recording", mats)]
    if ds in ("prefix", "middle", "aishell_full"):
        groups = sorted(set(id.split("S0")[0] for id in ids))
        assert len(groups) == 5
        clusters.append(
            (
                "room_prefix",
                {
                    m: np.stack(
                        [
                            v[[id.startswith(g + "S0") for id in ids]].sum(0)
                            for g in groups
                        ]
                    )
                    for m, v in mats.items()
                },
            )
        )
    if ds == "ali":
        groups = sorted(set(i.split("_M")[0] for i in ids))
        assert len(groups) == 6
        clusters.append(
            (
                "room_prefix",
                {
                    m: np.stack(
                        [
                            v[[id.startswith(g + "_M") for id in ids]].sum(0)
                            for g in groups
                        ]
                    )
                    for m, v in mats.items()
                },
            )
        )
    for unit, block in clusters:
        n = len(block["nemotron"])
        if n <= 1:
            continue
        weights = rng.multinomial(n, np.full(n, 1 / n), size=5000).astype("f")
        for label, num, den in [
            ("DER", "err", "ref"),
            ("Recovery", "recover", "missed"),
            ("Weak", "weak_hit", "weak"),
            ("SetDamage", "spoiled", "exact"),
            ("Net", "net", "ref"),
            ("OVDER", "ov_err", "ov_ref"),
        ]:
            boot = {}
            for m, a in block.items():
                numer = weights @ a[:, keys.index(num)]
                denom = weights @ a[:, keys.index(den)]
                boot[m] = np.divide(
                    numer, denom, where=denom > 0, out=np.full_like(numer, np.nan)
                )
            for m in names:
                for ctl in [
                    "nemotron",
                    "best_fixed_same_gate",
                    "same_groupB",
                    "attention",
                    "acoustic",
                    "fixed",
                    "full",
                    "m5_13",
                    "robust_fixed",
                    "robust_groupB",
                    "average_13",
                ]:
                    if ctl not in metrics:
                        continue
                    if ctl == m or metrics[ctl][label] is None:
                        continue
                    diff = boot[m] - boot[ctl]
                    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                    paired.append(
                        dict(
                            unit=unit,
                            n=n,
                            model=m,
                            control=ctl,
                            metric=label,
                            delta=metrics[m][label] - metrics[ctl][label],
                            lo=lo,
                            hi=hi,
                            valid=np.isfinite(diff).sum(),
                        )
                    )
    summary = {}
    for family in ["full", "m5", "m6", "contrast", "robust", "average"]:
        data = [
            metrics[family if family == "full" and s == 13 else f"{family}_{s}"]
            for s in (13, 42, 73)
            if (family if family == "full" and s == 13 else f"{family}_{s}") in metrics
        ]
        if data:
            summary[family] = {
                k: dict(
                    mean=float(np.mean([d[k] for d in data])),
                    variance=float(np.var([d[k] for d in data], ddof=1)),
                )
                for k in ["DER", "Recovery", "SetDamage", "Net", "FA", "OVDER"]
                if data[0][k] is not None
            }
    (OUT / f"{ds}_seeds.json").write_text(json.dumps(summary, indent=2))
    (OUT / f"{ds}_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False)
    )
    for suffix, data in [
        ("summary", [dict(model=m, **d) for m, d in metrics.items()]),
        ("bootstrap", paired),
    ]:
        if not data:
            continue
        with (OUT / f"{ds}_{suffix}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
    print(
        ds,
        "records",
        len(ids),
        "DER",
        {
            m: round(metrics[m]["DER"], 5)
            for m in (
                "nemotron",
                "full",
                "m5_13",
                "m6_13",
                "best_fixed_same_gate",
                "same_groupB",
                "oracle_gate",
            )
        },
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        aggregate(s)
