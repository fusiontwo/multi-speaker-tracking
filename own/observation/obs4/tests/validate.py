"""Read-only CPU regression checks against logged evidence. No training or GPU use."""

import csv, json, os
from pathlib import Path
import numpy as np

ROOT = Path("results")
RAW = ROOT / "raw"
OUT = ROOT / "aggregated"


def read(f):
    return json.loads(f.read_text())


def check_stats(d):
    summary = read(OUT / f"{d}_metrics.json")
    rows = list(csv.DictReader((OUT / f"{d}_paired.csv").open()))
    bykey = {(r["recording"], r["model"]): r for r in rows}
    assert len(bykey) == len(rows)
    for r in rows:

        def n(k):
            return int(r[k])

        assert (
            n("err") == n("miss") + n("fa") + n("conf") == n("ref") + n("fa") - n("hit")
        )
        assert n("ref") == n("missed") + n("base_hit")
        assert n("net") == n("recover") - n("damage") - n("fp")
        assert n("damage") == 0 and n("recover") <= n("missed")
        assert n("pred") - int(bykey[r["recording"], "nemotron"]["pred"]) == n(
            "recover"
        ) + n("fp")
        assert n("weak_hit") <= n("weak") and n("spoiled") <= n("exact")
    for m, s in summary.items():
        a = [v for v in rows if v["model"] == m]
        assert len(a) == s["records"]
        assert (
            abs(
                s["DER"] - sum(int(v["err"]) for v in a) / sum(int(v["ref"]) for v in a)
            )
            < 1e-12
        )
        assert (s["Weak"] is not None) == (d in ("N01", "confirm"))
    assert {"no_damage", "no_damage_loss", "oracle_gate", "m5_13", "m6_13"} <= set(
        summary
    )
    independent = RAW / f"phase_strict_{d}.csv"
    if independent.exists():
        for r in csv.DictReader(independent.open()):
            other = bykey[r["name"], r["model"]]
            for a, b in [
                ("ref", "ref"),
                ("rec", "recover"),
                ("fp", "fp"),
                ("clean", "exact"),
                ("harm", "spoiled"),
            ]:
                assert int(r[a]) == int(other[b]), (d, r["name"], r["model"], a, b)
    print(d, len(rows), "paired results OK")


def check_evidence():
    files = sorted(RAW.glob("evidence_*.npz"))
    assert len(files) >= 62
    n = 0
    for file in files:
        with np.load(file) as z:
            p = z["p"]
            base = z["prediction_nemotron"]
            assert np.isfinite(p).all() and p.shape[1:] == (24, 8)
            assert np.array_equal(base, np.packbits(p >= 0.5, axis=2))
            a = z["m5_13_a"]
            assert np.isin(a, [-1, 0, 1, 2, 3]).all()
            for key in [
                "m5_13",
                "best_fixed_same_gate",
                "same_groupB",
                "same_random",
                "full",
                "efficient",
            ]:
                h = z["prediction_" + key]
                assert not (base & ~h).any()
                add = h ^ base
                assert not (add & (add - 1)).any()
                if key not in ("full", "efficient"):
                    assert not add[a < 0].any()
            for j in range(4):
                mask = a == j
                assert np.array_equal(
                    z["prediction_m5_13"][mask], z[f"prediction_fixed_action{j}"][mask]
                )
            assert np.array_equal(
                z["prediction_best_fixed_same_gate"][a >= 0],
                z["prediction_fixed_action2"][a >= 0],
            )
            n += len(p)
    print(len(files), n, "blocks checked before scoring masks")


def check_paced():
    for mode in ("m5", "nemo", "efficient", "full", "q8"):
        d = read(RAW / f"paced_{mode}.json")
        assert d["dropped_10ms"] == 0 and d["steps"] == d["complete"]
        with np.load(RAW / f"paced_{mode}.npz") as z:
            assert np.array_equal(z["frame"].ravel(), np.arange(d["steps"] * 24))
            assert (z["frame"][:, 0] + 33 == z["input_through"]).all()
    for t in read(RAW / "causal_test.json").values():
        assert (
            t["frames_checked"] == 144
            and t["reset"]
            and t["altered_suffix"]
            and t["cut_suffix"]
        )
    print("paced timestamp checks and causal test record OK")


if __name__ == "__main__":
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    for d in ("confirm", "stress", "N01", "N11", "prefix", "middle", "ali"):
        check_stats(d)
    check_evidence()
    check_paced()
