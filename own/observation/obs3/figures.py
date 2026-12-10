"""Three editable vector figures at double-column width, from scored observations only."""

import json
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from fetch_model_assets import figure_bold_font
from language import RESULTS, rows as manifest_rows
from manifest import HERE, PROPOSAL

FONT = PROPOSAL / "evaluation/.venv/share/fonts/Times.TTF"
font_manager.fontManager.addfont(str(FONT))
font_manager.fontManager.addfont(str(figure_bold_font()))
if font_manager.FontProperties(fname=str(FONT)).get_name() != "Times New Roman":
    raise RuntimeError("Unexpected typeface")
mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "black",
        "axes.labelpad": 2,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.0,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "savefig.facecolor": "white",
        **{"axes.spines." + s: True for s in ("top", "bottom", "left", "right")},
    }
)
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
TITLES = [
    "Contextual Ambiguity in Speaker Attribution",
    "Spatial Discriminability under Speaker Interference",
    "Degradation of Speaker Identity under Limited Acoustic Evidence",
]
PURPLE = ["#352452", "#69458a", "#976eaa"]
BLUE = ["#184970", "#4283a3"]
ORANGE = ["#64311f", "#96502b", "#af6a29", "#c18a31"]
MARK = ["o", "s", "^", "D"]
LINE = ["-", "--", "-.", ":"]
LABEL = {
    "qwen30b": "Qwen3 30B",
    "qwen35b": "Qwen3.6 35B",
    "tuned4b": "Tuned Qwen 4B",
    "ecapa": "ECAPA",
    "resnet293": "ResNet293",
    "wavlm": "WavLM-Large",
    "eres2netv2": "ERes2NetV2",
}


def title(ax, s):
    ax.set_title(s, loc="left", pad=4)


def line(ax, x, rows, color, i, label, offset=0):
    v = rows.value.to_numpy(float)
    x = np.asarray(x) + offset
    ax.plot(
        x, v, marker=MARK[i], linestyle=LINE[i], markersize=3.7, linewidth=1.0, color=color, label=label
    )
    for xx, yy, lo, hi in zip(x, v, rows.lo, rows.hi):
        if np.all(np.isfinite([yy, lo, hi])):
            ax.vlines(xx, lo, hi, color=color, lw=0.8)
            ax.plot(
                [xx, xx],
                [lo, hi],
                linestyle="none",
                marker="_",
                markersize=4,
                color=color,
                markeredgewidth=0.8,
            )


def save(fig, name):
    fig.savefig(OUT / name, metadata={"Creator": "Matplotlib", "Title": fig._suptitle.get_text()})
    plt.close(fig)


def header(fig, i):
    fig.suptitle(TITLES[i - 1], x=0.5, y=0.985, va="top", fontsize=12, fontweight="bold")


def language(d, sel):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.23))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.81, bottom=0.37, wspace=0.28)
    header(fig, 1)
    ax, b = axes
    title(ax, "(a)  Lexical collision")
    title(b, "(b)  Context contribution")
    v = d[d.panel == "1a"]
    for i, m in enumerate(["qwen30b", "qwen35b", "tuned4b"]):
        g = v[v.series == m].set_index("x").reindex(["1", "2", "3"])
        line(ax, range(3), g, PURPLE[i], i, LABEL[m], (i - 1) * 0.055)
    nn = g.n.fillna(0).astype(int).tolist()
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=[f"{s}\n(n = {n})" for s, n in zip(["1", "2", "3+"], nn)],
        xlabel="Speakers using the same expression",
        ylabel="Attribution error (%)",
        xlim=(-0.33, 2.33),
        ylim=(-3, 103),
    )
    if nn[2] == 0:
        ax.text(2, 49, "No trials", ha="center", fontsize=7, color="#555555")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=3, handletextpad=0.35, columnspacing=0.6
    )
    conditions = ["current", "shuffled10", "ordered10", "ordered20"]
    for i, (s, color) in enumerate([("Unique", PURPLE[0]), ("Shared", PURPLE[2])]):
        g = d[(d.panel == "1b") & (d.series == s)].set_index("x").loc[conditions]
        line(b, range(4), g, color, i, s + " expression", (i - 0.5) * 0.055)
    b.axhline(0, color="#963f38", lw=0.7, zorder=0)
    b.set(
        xticks=range(4),
        xticklabels=["Current", "Shuffled\n10", "Ordered\n10", "Ordered\n20"],
        ylabel="Net recovery gain (pp)",
        xlabel="History supplied to " + LABEL[sel["text_main"]],
        xlim=(-0.28, 3.28),
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=2)
    bounds = json.loads((RESULTS / "language-bounds.json").read_text())["ordered20"]
    test_rows = d[(d.panel == "1a") & (d.series == sel["text_main"])]
    meetings = len({r["meeting"] for r in manifest_rows("targets") if r["role"] == "test"})
    fig.text(
        0.5,
        0.116,
        f"Identical inputs with 20 previous turns require at least {bounds['unavoidable_errors']} attribution errors in these {bounds['n']} trials.",
        ha="center",
        fontsize=8.1,
    )
    recovery = d[(d.panel == "3c") & (d.split == "single") & (d.x == "L")].set_index("series")
    single_n = int(d[(d.panel == "all_fail") & (d.x == "single")].n.iloc[0])
    summaries = []
    for modality, model in (("A", LABEL[sel["single"]["A"]]), ("S", sel["single"]["S"])):
        r = recovery.loc[modality]
        summaries.append(f"{model} {int(r.successes)}/{int(r.n)}")
    fig.text(
        0.5, 0.064, f"Language errors recovered in {single_n} single-speaker trials: " + "  ·  ".join(summaries),
        ha="center", fontsize=7.4,
    )
    fig.text(
        0.5,
        0.015,
        f"Source-level reference transcripts  ·  {int(test_rows.n.sum())} utterances, {meetings} test meetings  ·  95% meeting-bootstrap intervals",
        ha="center",
        fontsize=7.3,
    )
    save(fig, "fig1-language.pdf")


def spatial(d):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.12), gridspec_kw={"width_ratios": [1, 1, 1]})
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.32, wspace=0.34)
    header(fig, 2)
    cmap = LinearSegmentedColormap.from_list("spatial", ["#edf5f9", "#95bed0", "#165274"])
    models = ["Neural-SRP + head", "PhaseCoder + head"]
    angles = [5, 10, 15, 30, 60, 90]
    sirs = [0, -6, -12, -18, -24]
    for i, (ax, m) in enumerate(zip(axes, models)):
        g = d[(d.panel == "2-grid") & (d.series == m) & (d.metric == "weak")].copy()
        g["angle"] = g.x.astype(int)
        mat = g.pivot(index="sir", columns="angle", values="value").loc[sirs, angles]
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto", interpolation="nearest")
        for j, sir in enumerate(sirs):
            for k, angle in enumerate(angles):
                r = g[(g.angle == angle) & (g.sir == sir)].iloc[0]
                rgb = np.array(cmap(r.value / 100)[:3])
                linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                color = "black" if float(linear @ [0.2126, 0.7152, 0.0722]) > 0.179 else "white"
                ax.text(k, j - 0.15, f"{r.value:g}", ha="center", va="center", fontsize=8, color=color)
                ax.text(
                    k,
                    j + 0.20,
                    f"{r.lo:.0f}–{r.hi:.0f}",
                    ha="center",
                    va="center",
                    fontsize=6.0,
                    color=color,
                )
        title(ax, ("(a)" if i == 0 else "(b)") + "  " + m)
        ax.set(
            xticks=range(6),
            xticklabels=angles,
            yticks=range(5),
            yticklabels=sirs,
            xlabel="Angular separation (°)",
        )
        if i == 0:
            ax.set_ylabel("Weak speaker SIR (dB)")
    ax = axes[2]
    title(ax, "(c)  Spatial signatures")
    bins = ["0.4–0.6", "0.6–0.8", "0.8–0.9", "0.9–1.0"]
    for i, m in enumerate(models):
        g = d[(d.panel == "2c") & (d.series == m)].set_index("x").reindex(bins)
        line(ax, range(4), g, BLUE[i], i, m.split(" +")[0], (i - 0.5) * 0.08)
    ax.set(
        xticks=range(4),
        xticklabels=[".4–.6", ".6–.8", ".8–.9", "≥.9"],
        ylabel="Localization failure (%)",
        xlabel="Spatial signature similarity",
        ylim=(-3, 103),
        xlim=(-0.33, 3.33),
    )
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.24), handlelength=1.3)
    fig.text(0.07, 0.17, "Weak speaker recall (%)", fontsize=7.3)
    bar = fig.add_axes([0.26, 0.165, 0.20, 0.026])
    bar.imshow(np.arange(101)[None, :], aspect="auto", cmap=cmap, extent=(0, 100, 0, 1))
    bar.set(yticks=[], xticks=[0, 50, 100])
    bar.tick_params(labelsize=6, length=1.5, pad=1)
    bin_counts = ", ".join(str(int(n)) for n in g.n)
    fig.text(
        0.5,
        0.08,
        "200 pairs per cell  ·  Recall and 95% pair-bootstrap intervals  ·  "
        f"(c) Equal levels, n = {bin_counts} mixtures by bin",
        ha="center",
        fontsize=7.2,
    )
    stats = pd.read_csv(RESULTS / "mechanisms.csv")
    voice = stats[stats.contrast == "coincident_acoustic_choice_correct"].iloc[0]
    fig.text(
        0.5,
        0.023,
        f"In {int(voice.n)} same-seat trials, exact directions cap choice accuracy at 50%. "
        f"Voice identified the active candidate in {voice.value:.1f}% [95% CI {voice.lo:.1f}–{voice.hi:.1f}].",
        ha="center",
        fontsize=7.1,
    )
    save(fig, "fig2-spatial.pdf")


def acoustic(d, sel):
    fig = plt.figure(figsize=(7.16, 4.45))
    header(fig, 3)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.985,
        top=0.865,
        bottom=0.147,
        hspace=0.80,
        wspace=0.32,
        height_ratios=[1.05, 1],
    )
    ax = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, :])
    title(ax, "(a)  Speech duration in held-out meetings")
    title(b, "(b)  Embedding degradation")
    title(c, "(c)  Cross-modal error recovery on overlapped utterances")
    order = ["ecapa", "resnet293", "wavlm", "eres2netv2"]
    dur = [0.25, 0.5, 0.75, 1.0, 2.0]
    for i, m in enumerate(order):
        g = d[(d.panel == "3a") & (d.split == "test") & (d.series == m)].copy()
        g["dur"] = g.x.astype(float)
        g = g.set_index("dur").reindex(dur)
        line(ax, dur, g, ORANGE[i], i, LABEL[m], (i - 1.5) * 0.015)
    ax.set(
        xticks=dur,
        xticklabels=[".25", ".5", ".75", "1", "2"],
        xlabel="Observation duration (s)",
        ylabel="Attribution error (%)",
        ylim=(-2, max(5, d[(d.panel == "3a") & (d.split == "test")].hi.max() * 1.07)),
        xlim=(0.12, 2.13),
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=4,
        fontsize=6.7,
        handlelength=1.25,
        handletextpad=0.25,
        columnspacing=0.55,
    )
    sir = ["weak_only", "0", "-6", "-12", "-18", "-24"]
    for i, sec in enumerate([0.25, 0.5, 1.0, 2.0]):
        g = (
            d[
                (d.panel == "3b")
                & (d.split == "test")
                & (d.series == sel["acoustic_panel"])
                & (d.duration == sec)
            ]
            .set_index("x")
            .loc[list(map(str, sir))]
        )
        line(b, range(6), g, ORANGE[i], i, f"{sec:g} s", (i - 1.5) * 0.045)
    b.axhline(0, color="#963f38", lw=0.7, zorder=0)
    b.set(
        xticks=range(6),
        xticklabels=["Solo", "0", "−6", "−12", "−18", "−24"],
        xlabel="Target alone or mixture SIR (dB)",
        ylabel="Cosine margin (target − interferer)",
        xlim=(-0.32, 5.32),
    )
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=4,
        fontsize=7,
        handlelength=1.3,
        columnspacing=0.7,
    )
    g = d[(d.panel == "3c") & (d.split == "overlap")]
    mods = ["L", "S", "A"]
    names = ["Language", "Spatial", "Acoustic"]
    colors = [(105, 69, 138), (40, 106, 145), (172, 99, 49)]
    rgb = np.ones((3, 3, 3)) * 0.94
    for i, a in enumerate(mods):
        for j, bb in enumerate(mods):
            if a == bb:
                c.text(j, i, "—", ha="center", va="center", color="#777777")
                continue
            r = g[(g.x == a) & (g.series == bb)].iloc[0]
            val = r.value
            rgb[i, j] = 1 - (1 - np.array(colors[j]) / 255) * (
                0.15 + 0.55 * (val / 100 if np.isfinite(val) else 0)
            )
            interval = f"{r.lo:.0f}–{r.hi:.0f}" if np.isfinite(r.lo) else "CI n/a"
            number = f"{val:.1f}%   [{interval}]" if np.isfinite(val) else "No errors"
            c.text(j, i - 0.14, number, ha="center", va="center", fontsize=8)
            c.text(j, i + 0.23, f"{int(r.successes)} / {int(r.n)}", ha="center", va="center", fontsize=6.8)
    c.imshow(rgb, aspect="auto", interpolation="nearest")
    c.set(
        xticks=range(3),
        xticklabels=names,
        yticks=range(3),
        yticklabels=names,
        ylabel="Failed modality",
        xlabel="Recovering modality",
    )
    allfail = d[(d.panel == "all_fail") & (d.x == "overlap")].iloc[0]
    fig.text(
        0.5,
        0.04,
        f"(a) {int(d[(d.panel == '3a') & (d.split == 'test')].n.iloc[0])} held-out utterances, 3 crops each   ·   (b) {LABEL[sel['acoustic_panel']]}, 200 test pairs   ·   (c) All three failed on {int(allfail.failures)}/{int(allfail.n)} test utterances",
        ha="center",
        fontsize=7.1,
    )
    fig.text(
        0.5,
        0.013,
        "95% meeting (a, c) and pair (b) intervals. Exact-set recovery uses Qwen3.6, SRP-PHAT and offline DiariZen.",
        ha="center",
        fontsize=7,
    )
    save(fig, "fig3-acoustic.pdf")


if __name__ == "__main__":
    data = pd.read_csv(RESULTS / "estimates.csv", dtype={"x": str})
    selection = json.loads((RESULTS / "selection.json").read_text())
    language(data, selection)
    spatial(data)
    acoustic(data, selection)
