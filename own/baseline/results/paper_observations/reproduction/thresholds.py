"""Check whether apparent array dominance depends on the half-turn threshold."""

from common import ratio
from derive import csv, put


def main():
    d = csv("04_channel_ablation/channel_turns.csv.gz")
    w = d.pivot(index=["group", "session", "utterance_id"], columns="action", values="after")
    rows = []
    continuous = []
    for name in ["channel2", "channel4", "wide_a", "wide_b"]:
        h = w[[name, "channel7"]].dropna().reset_index()
        for k in [0.05, 0.25, 0.5, 0.75, 0.9, 0.95]:
            left = h[name] >= k
            right = h.channel7 >= k
            rows.append(
                dict(
                    action=name,
                    cut=k,
                    subset_only=(left & ~right).sum(),
                    full_only=(right & ~left).sum(),
                    both=(left & right).sum(),
                    neither=(~left & ~right).sum(),
                    **ratio(h.assign(delta=left.astype(int) - right.astype(int)), "delta"),
                )
            )
        diff = h[name] - h.channel7
        continuous.append(
            dict(
                action=name,
                greater=(diff > 1e-8).sum(),
                tie=(abs(diff) <= 1e-8).sum(),
                smaller=(diff < -1e-8).sum(),
                better_by_5pp=(diff > 0.05 + 1e-8).sum(),
                max_advantage=diff.max(),
                **ratio(h.assign(delta=diff), "delta"),
            )
        )
    put(rows, "threshold_sensitivity")
    put(continuous, "continuous_subset_advantage")


if __name__ == "__main__":
    main()
