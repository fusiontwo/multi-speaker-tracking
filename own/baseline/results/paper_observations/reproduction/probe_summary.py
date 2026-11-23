"""Compare nonnested reference-assisted measurements and the union over allowable actions."""

import pandas as pd
from common import OUT, ratio, save


def main():
    v = pd.read_csv(
        OUT / "06_recoverability/target_probe.csv.gz", dtype={"action": str, "mapped_slot": str}
    )
    rows = []
    for (session, uid), g in v.groupby(["session", "utterance_id"]):
        r = g.iloc[0]
        m = g.set_index("action")
        slots = m[~m.index.isin(["raw", "wearable"])]
        base = r.current_edits == 0
        raw = m.at["raw", "edits"] == 0
        wear = m.at["wearable", "edits"] == 0
        mapped = str(r.mapped_slot) in slots.index and slots.at[str(r.mapped_slot), "edits"] == 0
        any_slot = slots.edits.min() == 0
        for arm, ok in [
            ("Estimated RTTM", base),
            ("Timed raw mic", raw),
            ("Timed mapped slot", mapped),
            ("Timed best slot", any_slot),
            ("Target wearable", wear),
            ("Keep or timed raw", base or raw),
            ("Also any MCA slot", base or raw or any_slot),
            ("Also target wearable", base or raw or any_slot or wear),
        ]:
            rows.append(
                dict(group=session, utterance_id=uid, adequate=r.adequate, action=arm, exact=ok, base=base)
            )
    turns = pd.DataFrame(rows)
    save(turns, "06_recoverability/probe_outcomes.csv")
    out = []
    for name, h in [
        ("all", turns),
        ("inadequate", turns[~turns.adequate]),
        ("adequate", turns[turns.adequate]),
    ]:
        for a, g in h.groupby("action"):
            out.append(
                dict(
                    stratum=name,
                    action=a,
                    count=int(g.exact.sum()),
                    gain=(~g.base & g.exact).sum(),
                    damage=(g.base & ~g.exact).sum(),
                    **ratio(g, "exact"),
                )
            )
    save(pd.DataFrame(out), "tables/timing_target.csv")


if __name__ == "__main__":
    main()
