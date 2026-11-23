"""Evaluate transfer outside the physical rooms of the previously studied real cohorts."""

import pandas as pd
from context import OUT, PRE, load
from statistics_eval import evaluate


def main():
    base = pd.read_csv(OUT / "meeting_inventory.csv")
    historical = set(base.loc[base.cohort == "historical95", "room"])
    broader = set(base.room)
    th = {k: v["threshold"] for k, v in load(PRE / "verifier.json")["models"].items()}
    output = []
    for typ, old_file, new_file in [
        ("natural", "meeting_cases", "official_train_natural"),
        ("constructed", "known_meeting_mixtures", "official_train_constructed"),
    ]:
        old = pd.read_csv(OUT / (old_file + ".csv"))
        old = old[old.cohort == "other_meetings"] if "cohort" in old else old
        new = pd.read_csv(OUT / (new_file + ".csv"))
        for name, q in [
            ("other_meetings", old),
            ("other_meetings_outside_historical_rooms", old[~old.room.isin(historical)]),
            ("official_training", new),
            ("official_training_outside_prior_165_rooms", new[~new.room.isin(broader)]),
        ]:
            key = f"{typ}/{name}"
            rows, _ = evaluate(q, th, "room", key)
            for row in rows:
                row.update(
                    physical_rooms=q.room.nunique(), meetings=q.session.nunique(), cluster_unit="room"
                )
                if typ == "natural" and row["P"] == 0:
                    for col in [k for k in row if k.startswith("precision")]:
                        row[col] = float("nan")
            output.extend(rows)
    pd.DataFrame(output).to_csv(OUT / "room_transfer.csv", index=False)


if __name__ == "__main__":
    main()
