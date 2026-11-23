"""Draw the print-size plates. All marks read the CSVs produced by measure.py."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1795392000")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
BASE = PACKAGE.parents[1]
FONT = Path(os.environ.get("PAPER_TIMES_DIR", BASE / ".runtime/observation_fonts"))
for filename in ["Times.TTF", "Timesbd.TTF", "Timesi.TTF", "Timesbi.TTF"]:
    font_manager.fontManager.addfont(FONT / filename)
INK = "#20292d"
BLUE = "#16658b"
RUST = "#a34127"
GREY = "#576066"
RULE = "#d5d9da"
MAIN = "figures_main"
SUPP = "figures_supplementary"
ORDER = [
    ("overview", "A_evidence"),
    (MAIN, "B_overlap"),
    (MAIN, "C_participation"),
    (MAIN, "D_geometry"),
    (MAIN, "E_damage"),
    (SUPP, "S1_recoverability"),
]
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 8.6,
        "axes.labelsize": 8.8,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.55,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "single-observation-2026",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "hatch.linewidth": 0.5,
    }
)


def plate(w, h, title, context, box):
    f = plt.figure(figsize=(w, h))
    f.text(0.035, 0.975, title, ha="left", va="top", size=10.5, weight="bold")
    f.text(0.035, 1 - 0.265 / h, context, ha="left", va="top", size=8.25, color=GREY)
    return f, f.add_axes(box)


def save(root, f, folder, name):
    dest = root / folder / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    for fmt in ["pdf", "svg", "png"]:
        f.savefig(dest.with_suffix("." + fmt), dpi=360)
    # SVG backend emits trailing whitespace in glyph-outline path definitions.
    svg = dest.with_suffix(".svg")
    svg.write_text("\n".join(v.rstrip() for v in svg.read_text().splitlines()) + "\n")
    plt.close(f)


def data(root, name, **kw):
    return pd.read_csv(root / "data" / (name + ".csv"), **kw)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, lw=0.4, color=RULE)


def overview(root):
    d = data(root, "A_evidence", keep_default_na=False)
    fig, ax = plate(
        7.05,
        2.96,
        "Only local MCA links exact words to a speaker track in this probe",
        "NOTSOFAR  ·  32 turns with at least 50% overlap  ·  16 meetings",
        [0.035, 0.125, 0.936, 0.665],
    )
    ax.set(xlim=(0, 1), ylim=(0, 7))
    ax.axis("off")
    columns = [
        (0.01, "Baseline"),
        (0.204, "Tested input or output"),
        (0.493, "Exact\ntranscript"),
        (0.625, "Correct\ntrack"),
        (0.766, "ID-linked exact\ntranscript"),
        (0.927, "Azimuth\naccuracy"),
    ]
    for j, (x, title) in enumerate(columns):
        ax.text(x, 6.7, title, ha="left" if j < 2 else "center", va="center", size=8.6, weight="bold")
    ax.hlines([6.12, 0.04], 0, 1, color=INK, lw=0.6)
    for j, r in enumerate(d.itertuples()):
        y = 5.61 - j
        ax.text(
            columns[0][0],
            y,
            r.model,
            size=9.3,
            va="center",
            weight="bold" if r.model == "MCA-DCF-DS" else "normal",
        )
        ax.text(columns[1][0], y, r.condition, size=8.4, va="center")
        for n, value in enumerate(
            [r.exact_words, r.mapped_activity, r.linked_words, r.azimuth_accuracy], 2
        ):
            measured = value.isdigit()
            text = value if value != "N/A" else "—"
            focus = r.model == "MCA-DCF-DS" and n == 4
            ax.text(
                columns[n][0],
                y,
                text if not focus else f"{text} / {r.denominator}",
                va="center",
                ha="center",
                size=9.7 if measured else 8.4,
                weight="bold" if focus else "normal",
                color=BLUE if focus else INK if measured else GREY,
            )
    fig.text(
        0.04,
        0.054,
        "Counts of turns.    —  N/A for this output.    Unverified = no reference source angles.",
        size=8.3,
        color=GREY,
    )
    save(root, fig, *ORDER[0])


def overlap(root):
    d = data(root, "B_overlap")
    f, ax = plate(
        3.45,
        2.42,
        "Most heavily overlapped turns are missed",
        "NOTSOFAR  ·  22,117 turns  ·  93 meetings",
        [0.165, 0.215, 0.79, 0.55],
    )
    for m, color, mk, style, dy in [
        ("Community-1", INK, "o", "--", -3),
        ("MCA-DCF-DS (local)", BLUE, "s", "-", 4),
    ]:
        r = d[d.model == m]
        x = np.arange(len(r))
        ax.errorbar(
            x,
            r.miss_pct,
            yerr=[r.miss_pct - r.lo, r.hi - r.miss_pct],
            marker=mk,
            ms=3.6,
            mfc="white" if mk == "o" else color,
            mec=color,
            color=color,
            ls=style,
            lw=1.15,
            elinewidth=0.8,
            capsize=1.7,
            label=m,
        )
        ax.annotate(
            f"{r.miss_pct.iloc[-1]:.0f}%",
            (x[-1], r.miss_pct.iloc[-1]),
            xytext=(5, dy),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=8.2,
            weight="bold",
        )
    ax.set(
        xlim=(-0.16, 3.5),
        ylim=(0, 100),
        xticks=x,
        xticklabels=r.overlap_band,
        yticks=[0, 25, 50, 75, 100],
        xlabel="Turn time overlapping another speaker (%)",
        ylabel="Missed speaker turns (%)",
    )
    ax.legend(loc="upper left", fontsize=8.1, handlelength=1.65, labelspacing=0.34, borderpad=0.15)
    grid(ax)
    save(root, f, *ORDER[1])


def participation(root):
    d = data(root, "C_participation")
    f, ax = plate(
        3.45,
        1.97,
        "Less active speakers are missed more often",
        "NOTSOFAR  ·  9,734 matched turns  ·  93 meetings",
        [0.374, 0.29, 0.577, 0.40],
    )
    ax.axvline(0, color=GREY, lw=0.8, ls=":")
    for j, r in enumerate(d.itertuples()):
        y = 1 - j
        color = INK if j == 0 else BLUE
        ax.errorbar(
            r.gap_pp,
            y,
            xerr=[[r.gap_pp - r.lo], [r.hi - r.gap_pp]],
            fmt="o" if j == 0 else "s",
            color=color,
            mfc="white" if j == 0 else color,
            ms=4.5,
            elinewidth=1.15,
            capsize=2,
        )
        ax.annotate(
            f"+{r.gap_pp:.1f}",
            (r.gap_pp, y),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=color,
            size=8.4,
            weight="bold",
        )
    ax.set(ylim=(-0.43, 1.6), xlim=(-5, 30), xticks=[0, 10, 20, 30], yticks=[1, 0], yticklabels=d.model)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    f.text(0.50, 0.063, "Miss-rate gap by speaking time (bottom − top quartile, pp)", ha="center", size=8.6)
    save(root, f, *ORDER[2])


def geometry(root):
    d = data(root, "D_geometry")
    f, ax = plate(
        3.45,
        2.39,
        "PATSE gains 5 dB from 15° to 120°",
        "Six simulated rooms  ·  true target direction supplied",
        [0.163, 0.215, 0.787, 0.55],
    )
    grid(ax)
    ax.axhline(0, lw=0.75, color=GREY, ls="--")
    ax.fill_between(d.angle, d.lo, d.hi, color=BLUE, alpha=0.12, lw=0)
    ax.plot(d.angle, d.gain, color=BLUE, lw=1.3, marker="o", ms=3.1)
    ax.set(
        xlim=(-3, 183),
        ylim=(-2, 8),
        xticks=[0, 15, 45, 90, 120, 180],
        yticks=[-2, 0, 2, 4, 6, 8],
        xlabel="Target–interferer angular separation (°)",
        ylabel="SI-SDR gain over mic 0 (dB)",
    )
    save(root, f, *ORDER[3])


def damage(root):
    d = data(root, "E_replacements")
    f, ax = plate(
        3.45,
        2.32,
        "Recovery can erase correct transcripts",
        "NOTSOFAR  ·  61 turns  ·  18 meetings",
        [0.341, 0.23, 0.617, 0.50],
    )
    ax.axvline(0, lw=0.75, color=INK)
    for i, r in enumerate(d.itertuples()):
        y = len(d) - i - 1
        ax.barh(y, r.gained, 0.42, color=BLUE, zorder=2)
        ax.barh(y, -r.lost, 0.42, color="white", edgecolor=RUST, linewidth=0.8, zorder=2)
        for val, lo, hi in [(r.gained, r.gain_lo, r.gain_hi), (-r.lost, -r.loss_hi, -r.loss_lo)]:
            if lo == hi:
                continue
            ax.hlines(y, lo, hi, colors=INK, lw=0.62, zorder=3)
            ax.vlines([lo, hi], y - 0.095, y + 0.095, colors=INK, lw=0.62, zorder=3)
    ax.set(
        yticks=range(len(d) - 1, -1, -1),
        yticklabels=["MCA-DCF-DS (local)", "SpatialNet", "ArrayDPS (K = 2)", "PATSE (fixed DOA)"],
        xlim=(-15, 15),
        ylim=(-0.65, 3.66),
        xticks=[-15, -10, -5, 0, 5, 10, 15],
        xticklabels=["15", "10", "5", "0", "5", "10", "15"],
    )
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    for x, l, c in [(0.26, "Lost", RUST), (0.74, "Recovered", BLUE)]:
        ax.text(x, 1.035, l, transform=ax.transAxes, ha="center", size=8.6, color=c, weight="bold")
    f.text(0.54, 0.054, "Exact transcripts changed relative to mic 0 (turns)", ha="center", size=8.5)
    save(root, f, *ORDER[4])


def ceiling(root):
    d = data(root, "F_oracle")
    f, ax = plate(
        3.45,
        2.4,
        "A target wearable raises the oracle ceiling",
        "NOTSOFAR  ·  32 missed turns  ·  4 meetings",
        [0.365, 0.25, 0.59, 0.52],
    )
    vals = d.exact.to_numpy()
    ys = np.arange(len(d))[::-1]
    ax.barh(ys, vals, height=0.48, color=[GREY, "#b5c2c8", "#b5c2c8", BLUE])
    ax.scatter([0], [ys[0]], color=GREY, s=10, zorder=3, clip_on=False)
    ax.errorbar(
        vals, ys, xerr=[vals - d.lo, d.hi - vals], fmt="none", ecolor=INK, elinewidth=0.65, capsize=1.9
    )
    ax.set(yticks=ys, yticklabels=d.condition, ylim=(-0.55, 3.6), xlim=(0, 32), xticks=[0, 8, 16, 24, 32])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    f.text(0.53, 0.064, "Turns with exact transcripts (out of 32)", ha="center", size=8.6)
    save(root, f, *ORDER[5])


def main(root):
    for draw in (overview, overlap, participation, geometry, damage, ceiling):
        draw(root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=PACKAGE)
    main(ap.parse_args().output.resolve())
