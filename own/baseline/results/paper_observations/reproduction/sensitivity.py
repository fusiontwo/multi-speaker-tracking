"""Room clustering, conditional stage probabilities and paired intervention uncertainty."""

import pandas as pd
from common import MAN, lines, ratio
from derive import csv, put


def main():
    sessions = lines(MAN)
    rooms = {s["session"]: s["metadata"]["Room"] for s in sessions if s["dataset"] == "notsofar"}
    v = csv("01_failure_landscape/activity_turns.csv.gz")
    v = v[v.session.isin(v[v.model == "MCA / NSD"].session)].copy()
    v["room"] = v.session.map(rooms)
    assert not v.room.isna().any()
    v["q"] = pd.cut(v.percentile, [0, 0.25, 0.5, 0.75, 1], labels=range(1, 5))
    v["length"] = pd.cut(v.duration, [0, 1, 2, 5, 1e4])
    v["fraction"] = pd.cut(v.overlap, [-0.001, 0.01, 0.25, 0.75, 1.000001])
    v["miss"] = ~v.adequate
    rows = []
    effects = []
    for model, g in v.groupby("model"):
        u = (
            g.groupby(["session", "room", "length", "fraction", "q"], observed=True)
            .miss.agg(["mean", "size"])
            .unstack("q")
            .dropna(subset=[("mean", 1), ("mean", 4)])
        )
        mass = u["size"][[1, 4]].sum(axis=1)
        cells = pd.DataFrame(
            {
                "room": u.index.get_level_values("room"),
                "num": (u["mean"][1] - u["mean"][4]) * mass,
                "den": mass,
            }
        )
        for name, h in [
            ("all rooms", cells),
            *[(f"excluding {rm}", cells[cells.room != rm]) for rm in sorted(cells.room.unique())],
        ]:
            effects.append(dict(model=model, estimate=name, **ratio(h, "num", "den", "room")))
        for room, h in g.groupby("room"):
            rows.append(
                dict(
                    model=model,
                    room=room,
                    sessions=h.session.nunique(),
                    turns=len(h),
                    misses=int(h.miss.sum()),
                )
            )
    put(rows, "room_coverage")
    put(effects, "room_sensitivity")
    v = csv("01_failure_landscape/estimated_path_words.csv.gz").query("stage_word=='separated'")
    rows = []
    for label, g, positive in [
        ("All assessed", v, v.adequate),
        ("Adequate activity", v[v.adequate], v.edits == 0),
        ("Inadequate activity", v[~v.adequate], v.best_slot >= 0.5),
        ("All errors", v[v.outcome != "Correct activity and words"], v.outcome == "Mapped, word error"),
    ]:
        h = g.assign(hit=positive.reindex(g.index))
        rows.append(dict(denominator=label, count=h.hit.sum(), **ratio(h, "hit")))
    put(rows, "conditional_landscape")
    ch = csv("04_channel_ablation/channel_turns.csv.gz")
    w = ch.pivot(index=["session", "group", "utterance_id"], columns="action", values="after")
    rows = []
    for a, b in [
        ("channel4", "channel7"),
        ("wide_a", "channel4"),
        ("wide_b", "wide_a"),
        ("wide_b", "channel7"),
    ]:
        h = w[[a, b]].dropna()
        delta = ((h[a] >= 0.5).astype(int) - (h[b] >= 0.5).astype(int)).rename("effect").reset_index()
        rows.append(
            dict(
                first=a,
                second=b,
                first_only=(delta.effect > 0).sum(),
                second_only=(delta.effect < 0).sum(),
                **ratio(delta, "effect"),
            )
        )
    put(rows, "paired_layouts")
    v = csv("07_compute_tradeoff/channel_allocations.csv")
    v["net"] = v.gain - v.damage
    v = v.pivot(
        index=["group", "session", "fraction"], columns="policy", values=["gain", "damage", "net"]
    ).reset_index()
    rr = []
    for frac, g in v.groupby("fraction"):
        for metric in ["gain", "damage", "net"]:
            delta = pd.DataFrame(
                dict(
                    group=g["group"], delta=g[metric]["oracle_dynamic"] - g[metric]["oracle_fixed_channel7"]
                )
            )
            # Bootstrap per-recording difference, conditional on these globally optimized allocations; no reoptimization.
            rr.append(dict(fraction=frac, metric=metric, total=delta.delta.sum(), **ratio(delta, "delta")))
    put(rr, "conditional_budget_difference")
    q = csv("05_model_complementarity/matched_turns.csv.gz")
    rows = []
    for (ds, part, action), g in q.groupby(["dataset", "partial_clip", "action"]):
        rows.append(
            dict(
                dataset=ds,
                partially_clipped=part,
                action=action,
                turns=len(g),
                wrong=g.before_edits.gt(0).sum(),
                gain=g.recovery_success.sum(),
                damage=g.damage.sum(),
            )
        )
    put(rows, "crop_boundary_sensitivity")
    # Additional access to raw channels evaluated across corpus participants, no online use of participation ranks.
    q = ch[ch.action == "channel7"].merge(
        csv("03_spatial_effectiveness/spatialnet_words.csv.gz")[["utterance_id", "ground_truth_speaker"]],
        on="utterance_id",
        validate="one_to_one",
    )
    speakers = {}
    from activity import score

    for session in sessions:
        if session["dataset"] == "libricss" and session["split"] == "test":
            _, s, _ = score(session, session["utterances"], "reference", "manifest")
            z = pd.DataFrame(s).set_index("speaker").seconds
            rank = (z.rank() - 0.5) / len(z)
            for spk, r in rank.items():
                speakers[session["session"], str(spk)] = r
    q["quartile"] = [
        int(speakers[sid, str(spk)] * 4) + 1 for sid, spk in zip(q.session, q.ground_truth_speaker)
    ]
    put(
        q.groupby("quartile")
        .agg(
            turns=("gain", "size"), severe=("severe", "sum"), gain=("gain", "sum"), damage=("damage", "sum")
        )
        .reset_index(),
        "coverage_and_compute",
    )


if __name__ == "__main__":
    main()
