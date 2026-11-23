"""Frozen verifier on the other 72 local real meetings, with and without controlled overlap."""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from context import OUT, PRE, SPRINT, load, stable
from auxlib import manifests
import known_meetings
import meetings
from statistics_eval import evaluate


def run_one(row):
    sid = row["session"]
    root = SPRINT / "protected_primary"
    blind = pd.read_csv(root / "blind/train" / (sid + ".csv.gz"))
    blocks = blind.loc[(blind.policy == "add_immediate") & (blind.branch == 1), "block"].unique()
    chosen = sorted(sorted(blocks, key=lambda b: stable(f"extension/{sid}/{b}"))[:8])
    item = row, "official_train_transfer", chosen
    inventory, natural = meetings.one(item)
    return inventory, natural, known_meetings.one(item)


def main():
    meetings.META = known_meetings.META = manifests()
    rows = load(SPRINT / "protected_primary/train_audio.json")
    prior = {r["session"] for r in load(SPRINT / "audio_cohort.json")}
    assert len(rows) == 72 and not prior.intersection(r["session"] for r in rows)
    with ProcessPoolExecutor(3) as executor:
        groups = list(executor.map(run_one, rows))
    inventory, natural, constructed = zip(*groups)
    pd.DataFrame(inventory).to_csv(OUT / "official_train_inventory.csv", index=False)
    rules = load(PRE / "verifier.json")["models"]
    thresholds = {k: v["threshold"] for k, v in rules.items()}
    summary, sessions = [], []
    for name, chunks, clock in [("natural", natural, "block"), ("constructed", constructed, "trial")]:
        data = pd.DataFrame([r for group in chunks for r in group])
        data.to_csv(OUT / f"official_train_{name}.csv", index=False)
        for sid in [None, *(r["session"] for r in rows)]:
            subset = data if sid is None else data[data.session == sid].copy()
            unit = "session" if sid is None else "time_block"
            if sid is not None:
                subset["time_block"] = subset[clock] // (15 if name == "natural" else 1)
            scores, _ = evaluate(subset, thresholds, unit, f"official_train/{name}/{sid or 'all'}")
            for row in scores:
                row.update(rule="frozen", cluster_unit=unit)
                if name == "natural" and row["P"] == 0:
                    for col in [k for k in row if k.startswith("precision")]:
                        row[col] = float("nan")
            (summary if sid is None else sessions).extend(scores)
    pd.DataFrame(summary).to_csv(OUT / "official_train_metrics.csv", index=False)
    pd.DataFrame(sessions).to_csv(OUT / "official_train_session_metrics.csv", index=False)


if __name__ == "__main__":
    main()
