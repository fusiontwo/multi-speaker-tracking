"""Rebuild the scientific figures directly from per-candidate and per-session evidence tables."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from context import OUT, POLICIES

COLORS = ["#0072B2", "#CA6B00", "#007D67"]
NAMES = ["Acoustic", "Spatial", "Combined"]
MARKERS = ["o", "s", "^"]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "aux-reliability-20261124",
    }
)


def save(fig, folder, name):
    for ext in ["pdf", "svg", "png"]:
        meta = (
            {"Date": None}
            if ext == "svg"
            else {"CreationDate": None, "ModDate": None}
            if ext == "pdf"
            else {}
        )
        path = folder / f"{name}.{ext}"
        fig.savefig(path, dpi=480, bbox_inches="tight", pad_inches=0.08, metadata=meta)
        if ext == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def key(ax, i):
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.65)
    ax.set_title(i, loc="left", fontweight="bold")


def legend(fig, y, cols=3):
    handles = [
        Line2D([], [], marker=m, linestyle="none", color=c, label=l)
        for l, c, m in zip(NAMES, COLORS, MARKERS)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, y),
        ncol=cols,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.3,
    )


def coverage(folder):
    d = pd.read_csv(OUT / "coverage_strata.csv").query("variable=='parent'")
    z = np.arange(len(d))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.35]})
    a.bar(z - 0.17, 100 * d.old_known / d.n, 0.32, label="Original", color="#bcbcbc")
    a.bar(z + 0.17, 100 * d.current_known / d.n, 0.32, label="Expanded", color="#246d79")
    for j, v in enumerate(d.itertuples()):
        a.annotate(
            f"{v.current_known}/{v.n}",
            (j + 0.17, 100 * v.current_known / v.n),
            ha="center",
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=7,
        )
    a.set(
        xticks=z,
        xticklabels=d.category,
        ylim=(0, 67),
        xlabel="LibriCSS session family",
        ylabel="Ownership resolved (%)",
    )
    a.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.03))
    key(a, "(a) Reference coverage")
    table = pd.read_csv(OUT / "operating_points.csv").query("scope=='libricss/test'")
    b.axvspan(0, 10, color="#e5f3ee", zorder=0)
    b.axvline(10, color="#606060", lw=0.9, ls="--")
    for mode, c, m, n in zip(POLICIES, COLORS, MARKERS, NAMES):
        v = table[table.policy == mode].set_index("rule")
        x = 100 * v.loc[["frozen", "expanded_dev"], "FAR"]
        y = 100 * v.loc[["frozen", "expanded_dev"], "recall"]
        b.plot(x, y, color=c, alpha=0.8, lw=1)
        b.scatter(
            x.iloc[1],
            y.iloc[1],
            s=62,
            marker=m,
            edgecolor=c,
            facecolor="white",
            linewidths=1.3,
            zorder=3,
        )
        b.scatter(x.iloc[0], y.iloc[0], s=31, marker=m, color=c, zorder=4)
        dx, dy = (-6, 6) if n == "Combined" else (0, 7) if n == "Acoustic" else (2, 6)
        b.annotate(
            n,
            (x.iloc[0], y.iloc[0]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=c,
        )
    b.text(0.02, 0.96, "10% budget", transform=b.transAxes, va="top", fontsize=7, color="#45585a")
    b.set(
        xlim=(0, 32),
        ylim=(0, 106),
        xticks=[0, 10, 20, 30],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Test false acceptance (%)",
        ylabel="Distinct-speaker recall (%)",
    )
    key(b, "(b) Development-fixed thresholds")
    b.legend(
        handles=[
            Line2D([], [], marker="o", color="#333", lw=0, label="Original dev"),
            Line2D(
                [], [], marker="o", markerfacecolor="white", color="#333", lw=0, label="Expanded dev"
            ),
        ],
        loc="lower right",
        frameon=False,
        fontsize=7,
    )
    fig.subplots_adjust(wspace=0.4)
    save(fig, folder, "01_coverage_operating_points")


def generalization(folder):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})
    d = pd.read_csv(OUT / "session_metrics.csv")
    d = d[d.scope.str.fullmatch(r"parent/[6-9]/test") & (d.rule == "frozen")]
    for j, (mode, c, m) in enumerate(zip(POLICIES, COLORS, MARKERS)):
        q = d[d.policy == mode].sort_values("scope")
        y = q.FAR.to_numpy() * 100
        a.errorbar(
            np.arange(4) + (j - 1) * 0.19,
            y,
            yerr=[y - q.FAR_bin_lo.to_numpy() * 100, q.FAR_bin_hi.to_numpy() * 100 - y],
            marker=m,
            ls="none",
            color=c,
            ms=4,
            capsize=2,
            lw=0.85,
        )
    a.axhline(10, ls="--", color="#555", lw=1)
    a.set(
        xticks=range(4),
        xticklabels=["6\n14", "7\n14", "8\n13", "9\n8"],
        ylim=(-3, 82),
        ylabel="False acceptance (%)",
        xlabel="LibriCSS session family\nReference negatives (n)",
    )
    key(a, "(a) Natural LibriCSS proposals")
    t = pd.read_csv(OUT / "operating_points.csv")
    q = t[(t.scope == "notsofar/constructed_known_fields") & (t.rule == "frozen")].set_index("policy")
    for j, (mode, c, m) in enumerate(zip(POLICIES, COLORS, MARKERS)):
        for x, metric in enumerate(["recall", "FAR"]):
            v = q.loc[mode]
            y = v[metric] * 100
            b.errorbar(
                x + (j - 1) * 0.13,
                y,
                yerr=[[y - v[metric + "_lo"] * 100], [v[metric + "_hi"] * 100 - y]],
                marker=m,
                ls="none",
                color=c,
                ms=5,
                capsize=2,
                lw=1,
            )
    b.set(
        xticks=[0, 1],
        xticklabels=["Recall\n58 positives", "False acceptance\n50 negatives"],
        xlim=(-0.45, 1.45),
        ylim=(-4, 105),
        ylabel="Rate (%)",
    )
    key(b, "(b) Constructed meeting overlaps")
    legend(fig, 1.055)
    fig.subplots_adjust(wspace=0.4, top=0.83)
    save(fig, folder, "02_session_transfer")


def artifacts(folder):
    d = pd.read_csv(OUT / "control_rates.csv")
    keys = [
        "real_proposal_leakage",
        "native_background_or_tail",
        "MCA_context_artifact_whole",
        "digital_silence",
        "constructed_phase_scramble",
    ]
    labels = [
        "Same-speaker leakage",
        "SpatialNet source silence",
        "MCA context artifact",
        "Digital zero auxiliary",
        "Phase-scrambled speech",
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.45, 3.25), gridspec_kw={"width_ratios": [1.35, 1]})
    for i, (name, c, m) in enumerate(zip(POLICIES, COLORS, MARKERS)):
        q = d[d.policy == name].set_index("category").loc[keys]
        a.scatter(
            100 * q.accepted / q.n,
            np.arange(len(keys)) + (i - 1) * 0.17,
            color=c,
            marker=m,
            s=23,
            zorder=3,
        )
    a.set(
        yticks=range(len(keys)),
        yticklabels=[f"{x} ({n})" for x, n in zip(labels, [49, 60, 19, 60, 60])],
        xlabel="Accepted as distinct (%)",
        xlim=(-4, 106),
        xticks=[0, 25, 50, 75, 100],
    )
    a.invert_yaxis()
    a.axhline(2.5, color="#999", lw=0.7, ls=":")
    key(a, "(a) Negative controls")
    a.tick_params(axis="y", labelsize=8)
    e = pd.read_csv(OUT / "mc_context_evidence.csv")
    sel = e[(e.bin == -1) & e.material].sort_values(["session", "block"]).iloc[0]
    v = e[(e.session == sel.session) & (e.block == sel.block) & (e.bin >= 0)].sort_values("bin")
    x = (v.bin + 0.5) / 10
    b.plot(x, v.aux_dbfs, color="#007D67", marker="o", ms=3, label="Native MCA auxiliary")
    b.plot(
        x,
        v.aux_dbfs - v.minimum_gain,
        color="#705888",
        ls="--",
        marker="s",
        ms=2.6,
        label="Louder control history",
    )
    b.axhline(-85, color="#777", ls=":", lw=0.9)
    b.set(
        xlim=(0, 1),
        xlabel="Time in source-silent interval (s)",
        ylabel="Auxiliary RMS (dBFS)",
        xticks=[0, 0.25, 0.5, 0.75, 1],
    )
    key(b, "(b) Same-input context intervention")
    b.legend(frameon=False, fontsize=7, loc="best")
    tag = f"{sel.session} at {int(sel.block)} s"
    fig.subplots_adjust(wspace=0.56, top=0.82)
    legend(fig, 1.04)
    save(fig, folder, "03_artifact_controls")
    return tag


def main():
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    coverage(folder)
    generalization(folder)
    example = artifacts(folder)
    (folder / "captions.md").write_text(
        "# Figure captions\n\n"
        "**Figure 1.** Fraction of the original 452 LibriCSS proposals with reference-supported ownership, by parent session. "
        "The right panel uses identical test candidates for each score. Filled markers use original development thresholds and hollow markers use the same selection rule on expanded development labels. Acoustic operating points coincide. The shaded region is the target FAR budget.\n\n"
        "**Figure 2.** Frozen thresholds across the four previously examined LibriCSS session families and controlled sums of independently recorded fields in the other 100 NOTSOFAR meetings. Left whiskers are two-sided exact 95% binomial intervals conditional on the known negatives, without a within-session independence correction. Right whiskers resample meetings. Only 108 of 574 controlled overlaps met the directional-output dominance criteria.\n\n"
        "**Figure 3.** Acceptance of source-supported negatives, native source-silent outputs and constructed negative controls (below the dotted divider). The MCA subset comprises outputs with independently measured context-dependent energy. The right panel shows the first qualifying case in recording/time order, "
        f"{example}. Both counterfactual histories preserve the complete current microphone interval. The dashed trace is the larger RMS from the two histories in the matched slot. The dotted line is the materiality threshold. The example documents non-speech separation behavior.\n"
    )


if __name__ == "__main__":
    main()
