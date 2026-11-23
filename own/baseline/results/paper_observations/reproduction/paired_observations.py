"""Three publication figures from paired room queries, scored turns, and recording purchase receipts."""

import numpy as np
import pandas as pd
from common import BASE, MET, SEED, lines, read, ratio, save
from derive import csv
from graphics import BLUE, INK, page, panel, grid, export

OVERLAP = ["None", "0–25%", "25–75%", "75–100%"]


def spatial_results():
    q = csv("03_spatial_effectiveness/paired_bearings.csv")
    assert not q.duplicated(["angle", "room", "source"]).any()
    assert q.groupby(["angle", "room"]).rir_hash.nunique().eq(1).all()
    q["closer_to_target"] = q.si_sdr > q.other_si_sdr
    assert q.target_wins.eq(q.closer_to_target).all()
    both = q.pivot(index=["angle", "room"], columns="source", values="closer_to_target").reindex(
        columns=[0, 1]
    )
    assert both.notna().all().all()
    paired = (
        both.rename(columns={0: "first_target", 1: "second_target"})
        .assign(both_targets=both.all(axis=1))
        .reset_index()
    )
    save(paired, "tables/patse_paired_queries.csv")
    d = csv("03_spatial_effectiveness/spatialnet_words.csv.gz")
    rows = []
    for label in OVERLAP:
        g = d[d.overlap_bin == label]
        for key in ["raw", "energy", "saved_edits"]:
            rows.append(
                dict(
                    overlap=label,
                    measure=key,
                    edits=g[key].sum(),
                    words=g.words.sum(),
                    **ratio(g, key, "words"),
                )
            )
    estimates = pd.DataFrame(rows)
    save(estimates, "tables/spatialnet_paired_wer.csv")
    # Draw each of the nine parent sessions once per bootstrap index for both overlap groups.
    t = d.groupby(["group", "overlap_bin"])[["saved_edits", "words"]].sum()
    low = t.xs(OVERLAP[0], level="overlap_bin").sort_index()
    high = t.xs(OVERLAP[-1], level="overlap_bin").reindex(low.index)
    assert len(low) == 9 and high.notna().all().all()
    idx = np.random.default_rng(SEED).integers(0, len(low), (2000, len(low)))

    def rates(frame):
        a = frame.to_numpy()[idx].sum(axis=1)
        return a[:, 0] / a[:, 1]

    delta = high.saved_edits.sum() / high.words.sum() - low.saved_edits.sum() / low.words.sum()
    lo, hi = np.quantile(rates(high) - rates(low), [0.025, 0.975])
    save(
        pd.DataFrame(
            [
                dict(
                    contrast="75–100% minus no overlap",
                    clusters=len(low),
                    difference_pp=100 * delta,
                    lo_pp=100 * lo,
                    hi_pp=100 * hi,
                )
            ]
        ),
        "tables/spatialnet_overlap_contrast.csv",
    )
    return paired, estimates


def plot_spatial(paired, estimates):
    f = page(3.7)
    a = panel(f, [0.087, 0.34, 0.37, 0.43], "a")
    angles = sorted(paired.angle.unique())
    for result, mark, fill, edge, label in [
        (False, "x", "none", INK, "One or both failed"),
        (True, "o", BLUE, BLUE, "Both matched"),
    ]:
        g = paired[paired.both_targets.eq(result)]
        a.plot(
            g.angle.map(angles.index),
            g.room + 1,
            ls="",
            marker=mark,
            mfc=fill,
            mec=edge,
            color=edge,
            ms=5.1,
            mew=1,
            label=label,
        )
    a.set(
        xticks=range(len(angles)),
        xticklabels=angles,
        xlim=(-0.4, 7.4),
        ylim=(6.6, -0.7),
        yticks=range(1, 7),
        xlabel="Angle between speakers (degrees)",
        ylabel="Simulated room",
    )
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        columnspacing=0.6,
        handletextpad=0.1,
        fontsize=7.7,
    )
    b = panel(f, [0.60, 0.34, 0.365, 0.43], "b")
    for metric, color, marker, name, ls in [
        ("raw", INK, "s", "Microphone 0", "--"),
        ("energy", BLUE, "o", "SpatialNet", "-"),
    ]:
        r = estimates[estimates.measure == metric].set_index("overlap").loc[OVERLAP]
        b.errorbar(
            np.arange(4) + (-0.04 if metric == "raw" else 0.04),
            r.value * 100,
            yerr=[100 * (r.value - r.lo), 100 * (r.hi - r.value)],
            fmt=marker,
            ls=ls,
            mfc="white" if metric == "raw" else color,
            color=color,
            capsize=2,
            ms=4,
            lw=1.2,
            label=name,
        )
    grid(b, "y")
    b.legend(loc="upper left", fontsize=8, handlelength=1.3)
    b.set(
        xticks=range(4),
        xticklabels=["0", "0–25", "25–75", "75–100"],
        ylabel="Word error rate (%)",
        xlabel="Turn overlapped by another speaker (%)",
        ylim=(0, 102),
        yticks=[0, 25, 50, 75, 100],
    )
    export(f, "06_spatial_conditions")


def attribution_results():
    ids = csv("06_recoverability/mca_fixed_identity.csv")
    matched = csv("05_model_complementarity/matched_turns.csv.gz").query("action=='mca'")
    d = ids.merge(
        matched[["case", "utterance_id", "group", "before_edits", "edits"]],
        on=["case", "utterance_id"],
        validate="one_to_one",
    )
    extras = (
        csv("05_model_complementarity/unassigned_insertions.csv")
        .query("action=='mca'")
        .groupby("case")
        .I.sum()
    )
    d["words"] = d.before_edits.gt(0) & d.edits.eq(0)
    d["id"] = d.words & d.crop_assigned_slot.eq(d.recording_assigned_slot) & d.activity_coverage.ge(0.5)
    d["clean"] = d.id & d.case.map(extras).fillna(0).eq(0)
    assert (d.words == d.lexical_recovery).all() and (d.id == d.id_confirmed_lexical_recovery).all()
    rows = []
    for dataset, g in d.groupby("dataset"):
        for key in ["words", "id", "clean"]:
            wrong = g[g.before_edits > 0]
            rows.append(
                dict(
                    dataset=dataset,
                    endpoint=key,
                    count=int(wrong[key].sum()),
                    den=len(wrong),
                    **ratio(wrong, key),
                )
            )
    q = csv("01_failure_landscape/estimated_path_words.csv.gz")
    wide = q.pivot(
        index=["group", "utterance_id", "adequate"], columns="stage_word", values="edits"
    ).reset_index()
    wrong = wide[wide.raw.gt(0)].assign(recovered=lambda g: g.separated.eq(0))
    for adequate, g in wrong.groupby("adequate"):
        rows.append(
            dict(
                dataset="notsofar_continuous",
                endpoint="covered" if adequate else "missed",
                count=int(g.recovered.sum()),
                den=len(g),
                **ratio(g, "recovered"),
            )
        )
    estimates = pd.DataFrame(rows)
    save(estimates, "tables/attributed_recovery.csv")
    return estimates


def plot_attribution(estimates):
    f = page(3.5)
    a = panel(f, [0.103, 0.35, 0.365, 0.43], "a")
    steps = ["words", "id", "clean"]
    for dataset, col, mark, ls, name in [
        ("libricss", INK, "s", "--", "LibriCSS"),
        ("notsofar", BLUE, "o", "-", "NOTSOFAR"),
    ]:
        r = estimates[estimates.dataset == dataset].set_index("endpoint").loc[steps]
        x = np.arange(3) + (-0.06 if dataset == "libricss" else 0.06)
        a.plot(
            x,
            r["count"],
            ls,
            marker=mark,
            color=col,
            mfc="white" if dataset == "libricss" else col,
            ms=4.5,
            label=name,
        )
        for xx, n in zip(x, r["count"]):
            a.annotate(
                str(n),
                (xx, n),
                xytext=((-6, -10) if xx > 1.5 else (-7, 4)) if dataset == "libricss" else (6, 4),
                textcoords="offset points",
                color=col,
                fontsize=8.3,
            )
    grid(a, "y")
    a.set(
        xticks=range(3),
        xticklabels=["Exact\nwords", "+ correct\ntrack", "+ no extra\nstream words"],
        ylabel="Previously wrong turns recovered",
        xlabel="Requirements for counting a recovery",
        xlim=(-0.26, 2.32),
        ylim=(0, 18),
        yticks=[0, 5, 10, 15],
    )
    a.legend(loc="upper right", fontsize=8, handlelength=1.3)
    b = panel(f, [0.642, 0.35, 0.30, 0.43], "b")
    r = (
        estimates[estimates.dataset == "notsofar_continuous"]
        .set_index("endpoint")
        .loc[["missed", "covered"]]
    )
    for i, row in enumerate(r.itertuples()):
        b.errorbar(
            i,
            100 * row.value,
            yerr=[[100 * (row.value - row.lo)], [100 * (row.hi - row.value)]],
            fmt=["s", "o"][i],
            color=[INK, BLUE][i],
            mfc=["white", BLUE][i],
            ms=5,
            capsize=3,
        )
        b.text(i, row.hi * 100 + 2, f"{row.count}/{row.den}", ha="center", fontsize=8.8)
    b.set(
        xticks=[0, 1],
        xticklabels=["Missed\n(<50%)", "Covered\n(≥50%)"],
        xlim=(-0.5, 1.5),
        yticks=[0, 10, 20, 30, 40],
        ylim=(-2, 40),
        ylabel="Previously wrong turns recovered (%)",
        xlabel="Speaker-track coverage before separation",
    )
    grid(b, "y")
    export(f, "07_attributed_recovery")


def budget_results():
    cost = (
        csv("04_channel_ablation/recording_cost_outcomes.csv")
        .query("action=='channel7'")
        .sort_values("index")
        .reset_index(drop=True)
    )
    cost["condition"] = cost.session.str.split("_session").str[0]
    receipts = lines(BASE / "results/recovery_oracle/spatial_channel_budget.jsonl")
    policies = ["chronological_channel7", "low_margin_channel7"]
    retained = {r["policy"]: r for r in receipts if r["budget_fraction"] == 0.5 and r["policy"] in policies}
    assert len(cost) == 54 and cost.condition.nunique() == 6 and set(retained) == set(policies)
    groups = cost.groupby("condition", sort=True).indices
    condition_rows = []
    for name in policies:
        plan = retained[name]
        selected = cost.session.isin([x["session"] for x in plan["selected"]]).to_numpy()
        assert selected.sum() == 26 and all(x["action"] == "channel7" for x in plan["selected"])
        assert cost.loc[selected, "net"].sum() == plan["recovered_activity"] - plan["damage_utterances"]
        for label, ix in groups.items():
            condition_rows.append(
                dict(policy=name, condition=label, count=selected[ix].sum(), eligible=len(ix))
            )
    composition = pd.DataFrame(condition_rows)
    save(composition, "tables/budget_condition_mix.csv")
    common = read(MET / "estimated_spatial_budget/completion.json")["total_feature_wall_seconds"]
    # Match the archived action allowance; the common feature and 0.1 s decision allowance are outside it.
    cap = retained["low_margin_channel7"]["budget_seconds"] - common - 0.1
    samples = []
    # A uniform 26-recording subset, either unrestricted or stratified to the observed low-margin mix.
    for name, pools in [
        ("Any condition", [np.arange(len(cost))]),
        ("Same condition mix", list(groups.values())),
    ]:
        rng = np.random.default_rng(SEED)
        draws = 10000
        choose = np.zeros((draws, len(cost)), dtype=bool)
        low_ids = {x["session"] for x in retained["low_margin_channel7"]["selected"]}
        for ix in pools:
            k = int(cost.session.iloc[ix].isin(low_ids).sum())
            indexes = np.argsort(rng.random((draws, len(ix))), axis=1)[:, :k]
            choose[np.arange(draws)[:, None], ix[indexes]] = True
        assert np.all(choose.sum(axis=1) == 26)
        secs = choose.astype(int) @ cost.seconds.to_numpy()
        net = choose.astype(int) @ cost.net.to_numpy()
        ok = secs <= cap
        samples.append(
            pd.DataFrame(dict(control=name, draw=np.flatnonzero(ok), action_seconds=secs[ok], net=net[ok]))
        )
    draws = pd.concat(samples, ignore_index=True)
    save(draws, "07_compute_tradeoff/random_fixed7_controls.csv.gz")
    rows = []
    for name, g in draws.groupby("control", sort=False):
        lo, med, hi = g.net.quantile([0.025, 0.5, 0.975]).tolist()
        rows.append(
            dict(
                policy=name,
                net=med,
                low=lo,
                high=hi,
                feasible=len(g),
                attempted=10000,
                action_cap_seconds=cap,
            )
        )
    for name, plan in retained.items():
        rows.append(
            dict(
                policy=name,
                net=plan["recovered_activity"] - plan["damage_utterances"],
                low=np.nan,
                high=np.nan,
                feasible=1,
                attempted=1,
                action_cap_seconds=cap,
            )
        )
    stats = pd.DataFrame(rows)
    save(stats, "tables/budget_order_controls.csv")
    return composition, stats


def plot_budget(composition, stats):
    f = page(3.5)
    a = panel(f, [0.092, 0.35, 0.36, 0.43], "a")
    x = np.arange(6)
    for j, (name, label, col) in enumerate(
        [("chronological_channel7", "Input order", INK), ("low_margin_channel7", "Low margin", BLUE)]
    ):
        g = composition[composition.policy == name].sort_values("condition")
        a.bar(
            x + (j - 0.5) * 0.38,
            g["count"],
            width=0.35,
            color="white" if not j else col,
            hatch="///" if not j else None,
            edgecolor=col,
            lw=0.8,
            label=label,
        )
    a.set(
        xticks=x,
        xticklabels=["0S", "0L", "10", "20", "30", "40"],
        ylabel="Recordings processed (of 9)",
        xlabel="LibriCSS nominal overlap condition (%)",
        ylim=(0, 11.5),
        yticks=[0, 3, 6, 9],
    )
    a.legend(loc="upper center", fontsize=8, ncol=2, columnspacing=0.7, handlelength=1.25)
    grid(a, "y")
    b = panel(f, [0.665, 0.35, 0.28, 0.43], "b")
    names = ["chronological_channel7", "Any condition", "Same condition mix", "low_margin_channel7"]
    r = stats.set_index("policy").loc[names]
    for i, row in enumerate(r.itertuples()):
        if pd.isna(row.low):
            b.plot(row.net, 3 - i, marker="s" if i == 0 else "o", color=INK if i == 0 else BLUE, ms=4.8)
        else:
            b.errorbar(
                row.net,
                3 - i,
                xerr=[[row.net - row.low], [row.high - row.net]],
                fmt="D",
                mfc="white",
                color=INK,
                ms=3.7,
                capsize=3,
            )
        b.text(row.net, 3 - i + 0.18, f"{row.net:.0f}", ha="center", size=8.2)
    b.set(
        yticks=[3, 2, 1, 0],
        yticklabels=["Input order", "Random 26", "Random 26,\nsame mix", "Low margin"],
        ylim=(-0.46, 3.55),
        xlim=(0, 116),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Turns recovered minus turns lost",
    )
    grid(b)
    export(f, "S3_which_recordings", "figures_supplementary")


if __name__ == "__main__":
    plot_spatial(*spatial_results())
    plot_attribution(attribution_results())
    plot_budget(*budget_results())
