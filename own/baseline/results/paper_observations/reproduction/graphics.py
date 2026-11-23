"""Double-column scientific plates. Coordinates, intervals and sample sizes come from CSVs."""

import os

os.environ.setdefault("SOURCE_DATE_EPOCH", "1795392000")
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from common import OUT
from derive import csv

BLUE = "#23658A"
TEAL = "#117C71"
AMBER = "#BF7430"
RED = "#AF5035"
INK = "#232C33"
GREY = "#6C7981"
LIGHT = "#D8DFE2"
PURPLE = "#745D92"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#879299",
        "axes.linewidth": 0.55,
        "lines.linewidth": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "legend.fontsize": 7.1,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "multi-speaker-20261123",
        "hatch.linewidth": 0.7,
    }
)


def fig(n=3, h=2.7, weights=None):
    f, ax = plt.subplots(
        1, n, figsize=(7.1, h), layout="constrained", gridspec_kw={"width_ratios": weights or [1] * n}
    )
    f.set_constrained_layout_pads(w_pad=0.055, h_pad=0.055, wspace=0.07, hspace=0.06)
    return f, ax


def tag(ax, l, s):
    ax.set_title(f"({l})  {s}", loc="left", fontweight="bold", fontsize=8.7, pad=7)


def grid(ax):
    ax.grid(axis="y", color="#E4E7E8", lw=0.55)
    ax.set_axisbelow(True)


def ci(ax, x, g, factor=100, color=BLUE, marker="o", line="none", label=None):
    y = g.value.to_numpy() * factor
    err = np.stack([y - g.lo.to_numpy() * factor, g.hi.to_numpy() * factor - y]).clip(0)
    ax.errorbar(
        x, y, yerr=err, linestyle=line, color=color, fmt=marker, ms=4, capsize=2, lw=1.2, label=label
    )


def done(f, name, supp=False):
    dest = OUT / ("figures_supplementary" if supp else "figures_main") / name
    for ext in ["pdf", "svg", "png"]:
        f.savefig(str(dest) + "." + ext, dpi=360, facecolor="white")
    import re

    svg = dest.with_suffix(".svg")
    content = svg.read_text()
    for i, old in enumerate(dict.fromkeys(re.findall(r'<clipPath id="([^"]+)"', content))):
        content = content.replace(old, f"panel-clip-{i}")
    svg.write_text("\n".join(line.rstrip() for line in content.splitlines()) + "\n")
    plt.close(f)


def handles(cs, labels):
    return [Patch(facecolor=c, label=l) for c, l in zip(cs, labels)]


def flow():
    f, (a, b, c) = fig(h=2.72, weights=[1.18, 0.98, 0.94])
    stage = [
        "Insufficient speech time",
        "Concurrent-slot deficit",
        "Attribution disagreement",
        "Mapped, word error",
        "Correct activity and words",
    ]
    labels = ["Too little activity", "Slot deficit", "Attribution", "Word error", "Both correct"]
    colors = [INK, AMBER, PURPLE, "#AAC2D0", TEAL]
    v = csv("01_failure_landscape/landscape.csv").query("stage=='separated'")
    for ax, ks, ls in [(a, ["All", "1", "2", "3"], ["All", "1", "2", "3+"])]:
        bottom = np.zeros(len(ks))
        for name, col in zip(stage, colors):
            r = v[v.outcome == name].set_index("peak").loc[ks].value.to_numpy() * 100
            ax.bar(np.arange(len(ks)), r, 0.7, bottom=bottom, color=col, edgecolor="white", linewidth=0.35)
            bottom += r
        ax.set_xticks(range(4), ls)
        ax.set_xlabel("Peak active speakers")
        ax.set_ylabel("Share of reference turns (%)")
        ax.set_ylim(0, 100)
    tag(a, "a", "Turn outcomes")
    a.legend(
        handles=handles(colors, labels),
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.47, -0.29),
        columnspacing=0.6,
        handlelength=0.9,
        fontsize=6.5,
    )
    w = csv("tables/stage_changes.csv")
    order = [
        "Mapped activity",
        "Concurrent-slot deficit",
        "Attribution disagreement",
        "Insufficient speech time",
    ]
    w = w.set_index("stage").loc[order]
    xs = np.arange(4)
    b.bar(xs, w.gain, color=TEAL, width=0.62)
    b.bar(xs, -w.damage, color=RED, width=0.62)
    b.axhline(0, color=INK, lw=0.6)
    for i, (gg, dd) in enumerate(zip(w.gain, w.damage)):
        if gg:
            b.text(i, gg + 2, str(gg), ha="center", fontsize=7)
        if dd:
            b.text(i, -dd - 3, f"−{dd}", va="top", ha="center", fontsize=7)
    b.set_xticks(xs, ["Mapped", "Deficit", "Attrib.", "Low act."], rotation=33, ha="right")
    b.set_ylabel("Exact transcripts gained / lost")
    b.set_ylim(-24, 94)
    grid(b)
    tag(b, "b", "Audio intervention")
    v = (
        csv("tables/coverage_bounds.csv")
        .query("cut==0.5 and status=='One other slot covers half'")
        .sort_values("model")
    )
    capacity = (
        csv("tables/protected_capacity.csv")
        .query("denominator=='all misses' and status=='Retiming or reassignment possible'")
        .sort_values("model")
    )
    for j, (r, k) in enumerate(zip(v.itertuples(), capacity.itertuples())):
        for dx, pc, col in [(-0.18, 100 * r.turns / r.den, BLUE), (0.18, 100 * k.value, AMBER)]:
            c.bar(j + dx, pc, 0.32, color=col)
            c.text(j + dx, pc + 2, f"{pc:.0f}", ha="center", fontsize=6.8)
    c.set_xticks([0, 1], ["Comm.-1", "MCA"])
    c.set_ylim(0, 108)
    c.set_ylabel("Share of missed turns (%)")
    c.legend(
        handles=handles([BLUE, AMBER], ["Slot overlaps", "Capacity free"]),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=1,
        fontsize=6.4,
    )
    tag(c, "c", "Available capacity")
    done(f, "01_failure_landscape")


def speaker():
    f, (a, b, c) = fig(h=2.72, weights=[1.04, 1, 0.98])
    d = csv("02_speaker_coverage/strata.csv")
    for name, col, m, ls in [("Community-1", TEAL, "o", "-"), ("MCA / NSD", BLUE, "s", "--")]:
        s = d[(d.model == name) & (d.factor == "activity_bin") & (d.metric == "miss")].sort_values("level")
        ci(a, np.arange(4), s, color=col, marker=m, line=ls, label="Comm.-1" if m == "o" else "MCA")
    a.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
    a.set(xlabel="Speaking-time quartile", ylabel="Missed turns (%)", ylim=(0, 85))
    grid(a)
    a.legend(loc="lower left")
    tag(a, "a", "Participation rank")
    for ax, model, title, l in [
        (b, "Community-1", "Community-1", "b"),
        (c, "MCA / NSD", "MCA activity", "c"),
    ]:
        s = d[(d.model == model) & (d.factor == "overlap_bin+activity_bin") & (d.metric == "miss")].copy()
        s[["overlap", "q"]] = s.level.str.split("/", expand=True)
        y = (
            s.pivot(index="overlap", columns="q", values="value")
            .loc[["0–1%", "1–25%", "25–75%", "75–100%"]]
            .to_numpy()
            * 100
        )
        ax.pcolormesh(
            np.arange(5) - 0.5, np.arange(5) - 0.5, y, vmin=0, vmax=100, cmap="Blues", shading="flat"
        )
        ax.invert_yaxis()
        for (i, j), v in np.ndenumerate(y):
            ax.text(
                j, i, f"{v:.0f}", ha="center", va="center", color="white" if v >= 55 else INK, fontsize=8
            )
        ax.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
        ax.set_yticks(range(4), ["0–1", "1–25", "25–75", "75–100"] if ax is b else [""] * 4)
        ax.set_xlabel("Speaking-time quartile")
        if ax is b:
            ax.set_ylabel("Overlapped duration (%)")
        ax.tick_params(length=0)
        tag(ax, l, title)
    done(f, "02_speaker_coverage")


def spatial():
    f, (a, b, c) = fig(h=2.66, weights=[1.17, 1, 1])
    v = csv("03_spatial_effectiveness/paired_bearings.csv").query("source==0")
    for _, g in v.groupby("room"):
        a.plot(g.angle, g.gain, color="#B0C6CD", lw=0.75)
    s = csv("tables/bearings.csv")
    ci(a, s.angle, s, factor=1, color=BLUE, line="-")
    a.axhline(0, lw=0.65, ls="--", color=GREY)
    a.set_xticks([0, 45, 90, 135, 180])
    a.set(xlabel="Interferer angle (deg)", ylabel="Target SI-SDR gain (dB)")
    grid(a)
    tag(a, "a", "PATSE · known DOA")
    s = csv("03_spatial_effectiveness/spatialnet_overlap.csv")
    ci(b, np.arange(4), s, color=TEAL, line="-")
    b.set_xticks(range(4), ["0", "0–25", "25–75", "75–100"], rotation=23)
    b.set(xlabel="Overlapped duration (%)", ylabel="WER reduction (pp)", ylim=(0, 11))
    grid(b)
    tag(b, "b", "SpatialNet · known turns")
    s = (
        csv("tables/phase_probe.csv")
        .query("cohort=='all'")
        .set_index("feature")
        .loc[["magnitude", "SCM", "IPD", "PhaseCoder"]]
    )
    ci(c, np.arange(4), s, color=PURPLE, marker="D")
    c.set_xticks(range(4), ["Mag.", "SCM", "IPD", "PhaseCoder"], rotation=32, ha="right")
    c.set(ylabel="Identity probe accuracy (%)", ylim=(25, 65))
    grid(c)
    tag(c, "c", "Identity probe")
    done(f, "03_spatial_conditions")


def microphone():
    f, axs = plt.subplots(2, 2, figsize=(7.1, 4.02), layout="constrained")
    f.set_constrained_layout_pads(w_pad=0.06, h_pad=0.055, wspace=0.07, hspace=0.11)
    a, b, c, d = axs.ravel()
    v = csv("tables/channel_outcomes.csv")
    s = (
        v.query("cohort=='all' and metric=='adequate'")
        .set_index("action")
        .loc[["mono SC", "channel2", "channel4", "channel7"]]
    )
    ci(a, np.arange(4), s, color=BLUE)
    a.set_xticks(range(4), ["SC¹", "2", "4", "7"])
    a.set(ylabel="Adequate turns (%)", ylim=(0, 105), xlabel="Input microphones")
    grid(a)
    tag(a, "a", "Activity coverage")
    v = csv("tables/channel_rtf.csv")
    s = v.query("cohort=='all'").sort_values("action")
    ci(b, range(3), s, color=TEAL, factor=1, marker="s")
    b.set_xticks(range(3), ["2", "4", "7"])
    b.set(xlabel="Input microphones", ylabel="Additional RTF", ylim=(0, 0.12))
    grid(b)
    tag(b, "b", "Measured runtime")
    v = csv("tables/channel_outcomes.csv")
    s = v.query("cohort=='OV30' and metric=='adequate'").set_index("action")
    order = ["channel4", "wide_a", "wide_b", "channel7"]
    ci(c, range(4), s.loc[order], color=PURPLE, marker="D")
    c.set_xticks(range(4), ["4\n7.36", "4a\n8.50", "4b\n8.50", "7\n8.50"])
    c.set(xlabel="Mics / aperture (cm)", ylabel="Adequate turns (%)")
    grid(c)
    tag(c, "c", "Aperture control")
    s = csv("tables/threshold_sensitivity.csv").query("action=='channel4'")
    for field, label, col, m, ls in [
        ("subset_only", "Only 4 mics", AMBER, "s", "--"),
        ("full_only", "Only 7 mics", BLUE, "o", "-"),
    ]:
        d.plot(s.cut * 100, 100 * s[field] / s.n, color=col, marker=m, ms=3.6, ls=ls, label=label)
    d.set(xlabel="Required target coverage (%)", ylabel="Exclusive successes (%)", ylim=(-0.2, 11))
    d.set_xticks([5, 25, 50, 75, 95])
    d.legend(loc="upper left")
    grid(d)
    tag(d, "d", "When subsets disagree")
    done(f, "04_microphone_layouts")


def models():
    f, (a, b, c) = fig(h=2.95, weights=[0.8, 1.04, 1.03])
    d = csv("05_model_complementarity/matched_turns.csv.gz")
    acts = ["channel1", "spatialnet", "mca", "arraydps"]
    d["delta"] = d.recovery_success.astype(int) - d.damage.astype(int)
    m = d.pivot(index=["dataset", "case", "utterance_id"], columns="action", values="delta")[
        acts
    ].sort_index()
    a.pcolormesh(
        np.arange(5) - 0.5,
        np.arange(len(m) + 1) - 0.5,
        m.to_numpy(),
        cmap=ListedColormap([RED, "#EDEFEF", TEAL]),
        vmin=-1,
        vmax=1,
        shading="flat",
    )
    a.invert_yaxis()
    a.axhline(35.5, color=INK, lw=0.7)
    a.set_yticks([17.5, 66], ["LibriCSS", "NOTSOFAR"])
    a.set_xticks(range(4), ["Mic 1", "SpatialNet", "MCA", "ArrayDPS"], rotation=45, ha="right")
    a.tick_params(length=0)
    tag(a, "a", "All 97 turns")
    s = csv("tables/complementarity.csv")
    for ax, ds, l in [(b, "libricss", "b"), (c, "notsofar", "c")]:
        g = s[s.dataset == ds].set_index("action").loc[acts]
        y = np.arange(4)
        ax.barh(y, g.gain, color=TEAL, height=0.5)
        ax.barh(y, -g.damage, color=RED, height=0.5)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_yticks(y, ["Mic 1", "SpatialNet", "MCA", "ArrayDPS"] if ax is b else [""] * 4)
        ax.invert_yaxis()
        ax.set_xlim(-8.7, 17.5)
        ax.set_xticks([-5, 0, 5, 10, 15])
        ax.set_xlabel("Turns lost  /  gained")
        for j, r in enumerate(g.itertuples()):
            ax.text(r.gain + 0.4, j, str(r.gain), fontsize=7, va="center")
            if r.damage:
                ax.text(-r.damage - 0.35, j, "−" + str(r.damage), fontsize=7, ha="right", va="center")
        tag(ax, l, "LibriCSS · 36 turns" if ax is b else "NOTSOFAR · 61 turns")
    done(f, "05_model_complementarity")


def recover():
    f, (a, b, c) = fig(h=2.85, weights=[1, 0.97, 1.13])
    s = csv("tables/complementarity.csv").query("action=='mca'")
    for j, (ds, col, m) in enumerate([("libricss", TEAL, "o"), ("notsofar", BLUE, "s")]):
        r = s[s.dataset == ds].iloc[0]
        y = [r.gain, r.confirmed, r.clean_id_gain]
        a.plot(
            range(3),
            y,
            marker=m,
            color=col,
            ls="--" if j else "-",
            label="LibriCSS" if not j else "NOTSOFAR",
        )
        for k, v in enumerate(y):
            a.annotate(
                str(int(v)),
                (k, v),
                xytext=((-8 if k == 2 else 0), 5 if not j else -10),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=col,
            )
    a.set_xticks(range(3), ["Words", "+ ID", "+ Clean"])
    a.set(xlabel="Acceptance requirement", ylabel="Recovered MC turns", ylim=(0, 18))
    a.legend(loc="upper right", fontsize=6.2)
    grid(a)
    tag(a, "a", "Evidence for recovery")
    s = csv("tables/timing_target.csv").query("stratum=='all'").set_index("action")
    order = ["Estimated RTTM", "Timed raw mic", "Timed mapped slot", "Timed best slot", "Target wearable"]
    labels = ["Estimated", "Timed mic", "Mapped slot", "Best slot", "Wearable"]
    ci(b, range(5), s.loc[order], color=PURPLE)
    b.set_xticks(range(5), labels, rotation=48, ha="right")
    b.set(ylabel="Exact turns (%)", ylim=(0, 100))
    grid(b)
    tag(b, "b", "Privileged inputs")
    s = csv("tables/timing_target.csv")
    order = ["Estimated RTTM", "Keep or timed raw", "Also any MCA slot", "Also target wearable"]
    for sg, col, m in [("inadequate", BLUE, "s"), ("adequate", TEAL, "o")]:
        v = s[s.stratum == sg].set_index("action").loc[order]
        ci(
            c,
            np.arange(4) + (-0.05 if sg == "inadequate" else 0.05),
            v,
            color=col,
            marker=m,
            line="--" if sg == "inadequate" else "-",
            label="Missed" if sg == "inadequate" else "Covered",
        )
    c.set_xticks(range(4), ["Current", "+ Mic", "+ Slots", "+ Wearer"], rotation=32, ha="right")
    c.set(xlabel="Cumulative oracle options", ylabel="Exact turns (%)", ylim=(-3, 103))
    c.legend(loc="best", fontsize=6.7)
    grid(c)
    tag(c, "c", "Oracle options")
    done(f, "06_recoverability")


def compute():
    f, (a, b, c) = fig(h=2.75, weights=[1.2, 1, 1])
    d = csv("07_compute_tradeoff/channel_policies.csv")
    modes = [
        ("chronological_channel7", "Fixed 7", BLUE, "o", "-"),
        ("low_margin_channel7", "Low margin", PURPLE, "v", ":"),
        ("oracle_fixed_channel7", "Oracle 7", AMBER, "s", "--"),
        ("oracle_dynamic", "Oracle 2/4/7", TEAL, "D", "-."),
    ]
    for name, label, col, m, ls in modes:
        s = d[d.policy == name].sort_values("fraction")
        a.plot(s.fraction * 100, s.net, color=col, marker=m, ms=3, ls=ls, label=label)
    a.set(xlabel="Additional budget (%)", ylabel="Net activity recoveries")
    a.legend(fontsize=6.4)
    grid(a)
    tag(a, "a", "Budgeted interventions")
    s = csv("07_compute_tradeoff/optimizer_recheck.csv")
    s = s[s.policy.str.endswith("net_objective")]
    for name, col, m, ls in [
        ("oracle_dynamic_net_objective", TEAL, "D", "-"),
        ("oracle_fixed_channel7_net_objective", AMBER, "s", "--"),
    ]:
        q = s[s.policy == name]
        x = q.fraction * 100 + (-0.8 if m == "D" else 0.8)
        b.plot(x, q.gain - q.damage, color=col, marker=m, ls=ls, label="2/4/7" if m == "D" else "Fixed 7")
    b.set_xticks([50, 100])
    b.set(xlabel="Additional budget (%)", ylabel="Net-optimal recoveries")
    b.legend(fontsize=6.4)
    grid(b)
    tag(b, "b", "Net objective")
    s = d[d.policy == "oracle_dynamic"].sort_values("fraction")
    bot = np.zeros(len(s))
    for k, col in zip([2, 4, 7], [GREY, AMBER, BLUE]):
        v = s[f"channel{k}"].to_numpy()
        c.bar(s.fraction * 100, v, bottom=bot, width=4, color=col, edgecolor="white", lw=0.3, label=str(k))
        bot += v
    c.set(xlabel="Additional budget (%)", ylabel="Recordings purchased")
    c.legend(
        title="Mics",
        title_fontsize=7,
        ncol=3,
        columnspacing=0.45,
        handlelength=0.65,
        loc="upper left",
        fontsize=6.5,
    )
    grid(c)
    tag(c, "c", "Oracle purchases")
    done(f, "07_compute_budget")


if __name__ == "__main__":
    import sys

    for fn in (flow, speaker, spatial, microphone, models, recover, compute):
        if len(sys.argv) == 1 or fn.__name__ in sys.argv:
            fn()
