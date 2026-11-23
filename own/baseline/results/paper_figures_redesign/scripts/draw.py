"""Draw the print-size plates. All marks read the CSVs produced by measure.py."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1795392000")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
BASE = PACKAGE.parents[1]
FONT = Path(os.environ.get("PAPER_TIMES_DIR", BASE / ".runtime/observation_fonts"))
for filename in ["Times.TTF", "Timesbd.TTF", "Timesi.TTF", "Timesbi.TTF"]:
    font_manager.fontManager.addfont(FONT / filename)
INK = "#20292d"
BLUE = "#16658b"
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
    }
)


PLATES = {p["path"]: p for p in json.loads((PACKAGE / "captions/plates.json").read_text())}


def plate(w, h, box):
    fig = plt.figure(figsize=(w, h))
    return fig, fig.add_axes(box)


def add_caption(fig, meta):
    # Wrap in physical points using the same native TNR files as the printed marks.
    font_size = 9
    regular = FontProperties(fname=FONT / "Times.TTF", size=font_size)
    bold = FontProperties(fname=FONT / "Timesbd.TTF", size=font_size)
    renderer = fig.canvas.get_renderer()

    def width(s, prop):
        return renderer.get_text_width_height_descent(s, prop, False)[0] / fig.dpi

    w, h = fig.get_size_inches()
    margin = 0.065 if w < 4 else 0.11
    lead = 11.35 / 72
    label = meta["label"] + "."
    indent = width(label + "  ", bold)
    lines = []
    line = []
    for word in meta["short_caption"].split():
        candidate = " ".join(line + [word])
        if line and width(candidate, regular) > w - 2 * margin - (indent if not lines else 0) - 0.045:
            lines.append(" ".join(line))
            line = []
        line.append(word)
    lines.append(" ".join(line))
    extra = len(lines) * lead + 0.10
    bounds = [(ax, ax.get_position().bounds) for ax in fig.axes]
    fig.set_size_inches(w, h + extra)
    for ax, (x, y, aw, ah) in bounds:
        ax.set_position((x, (extra + y * h) / (h + extra), aw, ah * h / (h + extra)))
    bottom = extra - 0.025
    fig.text(margin / w, bottom / (h + extra), label, fontproperties=bold, va="top")
    for j, line in enumerate(lines):
        fig.text(
            (margin + (indent if j == 0 else 0)) / w,
            (bottom - j * lead) / (h + extra),
            line,
            fontproperties=regular,
            va="top",
        )


def save(root, f, folder, name):
    add_caption(f, PLATES[folder + "/" + name])
    f.canvas.draw()
    bounds = f.get_tightbbox(f.canvas.get_renderer())
    w, h = f.get_size_inches()
    if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > w or bounds.y1 > h:
        raise ValueError(f"{name} has marks outside the page: {bounds.extents}")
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
    table = data(root, "A_evidence", keep_default_na=False).set_index("model")
    f, ax = plate(7.05, 1.82, [0.016, 0.025, 0.968, 0.945])
    ax.set(xlim=(0, 1), ylim=(0, 7.3))
    ax.axis("off")
    columns = [
        (0.005, "Baseline"),
        (0.20, "Tested output or condition"),
        (0.585, "Exact\ntranscript"),
        (0.735, "Correct track\ncovers ≥50%"),
        (0.912, "Exact words on\ncorrect track"),
    ]
    for j, (x, title) in enumerate(columns):
        ax.text(x, 6.68, title, ha="left" if j < 2 else "center", va="center", weight="bold", size=9)
    ax.hlines([6.02, 0.05], 0, 1, color=INK, lw=0.65)
    conditions = {
        "SpatialNet": "Blind separation",
        "ArrayDPS": "Separation, true count (2)",
        "PATSE": "Extraction at 0° and 180°",
        "MCA-DCF-DS": "Local multi-channel branch",
        "Beyond DER": "Local diarizer, no author pretraining",
        "PhaseCoder": "Bearing, no reference angles",
    }
    for j, (model, condition) in enumerate(conditions.items()):
        r = table.loc[model]
        y = 5.52 - j
        ax.text(columns[0][0], y, model, va="center", size=9.1)
        ax.text(columns[1][0], y, condition, va="center", size=8.5)
        for (x, _), key in zip(columns[2:], ["exact_words", "mapped_activity", "linked_words"]):
            val = r[key]
            available = val != "N/A"
            ax.text(
                x,
                y,
                f"{val}/{r.denominator}" if available else "N/A",
                ha="center",
                va="center",
                color=(BLUE if key == "linked_words" else INK) if available else GREY,
                weight="bold" if available and key == "linked_words" else "normal",
                size=9.2,
            )
    save(root, f, *ORDER[0])


def overlap(root):
    d = data(root, "B_timing_rates")
    f, ax = plate(3.45, 1.40, [0.30, 0.32, 0.63, 0.61])
    for i, r in enumerate(d.itertuples()):
        color = BLUE if i == 0 else INK
        ax.errorbar(
            r.pct,
            1 - i,
            xerr=[[r.pct - r.lo], [r.hi - r.pct]],
            fmt="s" if i == 0 else "o",
            mfc=color if i == 0 else "white",
            color=color,
            ms=4.3,
            capsize=2,
        )
        ax.annotate(
            f"{r.pct:.1f}%",
            (r.pct, 1 - i),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            size=8.5,
            color=color,
        )
    ax.set(
        xlim=(0, 50),
        ylim=(-0.4, 1.7),
        xticks=[0, 10, 20, 30, 40, 50],
        yticks=[1, 0],
        yticklabels=d.condition,
        xlabel="Shared misses covered by Beyond DER (%)",
    )
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    save(root, f, *ORDER[1])


def participation(root):
    d = data(root, "C_quartile_rates").set_index(["model", "quartile"])
    f, ax = plate(3.45, 1.98, [0.145, 0.26, 0.75, 0.675])
    x = np.arange(3)
    models = ["Community-1", "Best of both (oracle)", "Best of three (oracle)"]
    for q, color, marker, style, label in [
        (1, BLUE, "s", "-", "Least speaking time (bottom 25%)"),
        (4, INK, "o", "--", "Most speaking time (top 25%)"),
    ]:
        r = d.loc[[(m, q) for m in models]]
        ax.errorbar(
            x,
            r.miss_pct,
            yerr=[r.miss_pct - r.lo, r.hi - r.miss_pct],
            color=color,
            mfc=color if q == 1 else "white",
            marker=marker,
            ms=3.8,
            lw=1.1,
            capsize=2,
            ls=style,
            label=label,
        )
    ax.set(
        xlim=(-0.19, 2.21),
        ylim=(0, 83),
        xticks=x,
        xticklabels=["Community-1", "+ MCA-DCF-DS\n(local, oracle)", "+ local Beyond DER\n(oracle)"],
        yticks=[0, 20, 40, 60, 80],
        ylabel="Missed speaker turns (%)",
    )
    grid(ax)
    ax.legend(loc="upper left", handlelength=1.65, fontsize=8, borderpad=0.06, labelspacing=0.28)
    save(root, f, *ORDER[2])


def geometry(root):
    d = data(root, "D_geometry")
    f, ax = plate(3.45, 1.89, [0.155, 0.255, 0.79, 0.675])
    grid(ax)
    ax.axhline(0, color=GREY, ls="--", lw=0.65)
    ax.fill_between(d.angle, d.lo, d.hi, color=BLUE, alpha=0.13, lw=0)
    ax.plot(d.angle, d.gain, color=BLUE, lw=1.25, marker="o", ms=3.3)
    ax.set(
        xlim=(-3, 183),
        ylim=(-2, 8),
        xticks=[0, 15, 45, 90, 120, 180],
        yticks=[-2, 0, 2, 4, 6, 8],
        xlabel="Angle between target and interferer (degrees)",
        ylabel="SI-SDR gain over mic 0 (dB)",
    )
    save(root, f, *ORDER[3])


def damage(root):
    d = (
        data(root, "E_recovery_by_track")
        .query("coverage_threshold==0.5 and transition=='gained'")
        .set_index("tracked")
    )
    f, ax = plate(3.45, 1.53, [0.34, 0.32, 0.60, 0.60])
    for i, tracked in enumerate([True, False]):
        r = d.loc[tracked]
        color = BLUE if tracked else INK
        ax.errorbar(
            r.pct,
            1 - i,
            xerr=[[r.pct - r.lo], [r.hi - r.pct]],
            fmt="s" if tracked else "o",
            mfc=color if tracked else "white",
            color=color,
            ms=4.2,
            capsize=2,
            clip_on=False,
        )
        ax.annotate(
            f"{int(r.numerator)}/{int(r.denominator)}",
            (r.pct, 1 - i),
            xytext=(0 if tracked else 8, 5),
            textcoords="offset points",
            ha="center",
            size=8.5,
            color=color,
        )
    ax.set(
        xlim=(0, 30),
        xticks=[0, 10, 20, 30],
        ylim=(-0.46, 1.65),
        yticks=[1, 0],
        yticklabels=["Track covers ≥50%", "Track covers <50%"],
        xlabel="Transcription errors corrected (%)",
    )
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    save(root, f, *ORDER[4])


def ceiling(root):
    d = data(root, "F_oracle")
    f, ax = plate(3.45, 1.67, [0.40, 0.28, 0.55, 0.66])
    ys = np.arange(len(d))[::-1]
    ax.barh(ys, d.exact, height=0.42, color=[GREY, "#bbc5c9", "#bbc5c9", BLUE])
    ax.scatter([0], [ys[0]], color=GREY, s=10, zorder=3, clip_on=False)
    ax.errorbar(
        d.exact,
        ys,
        xerr=[d.exact - d.lo, d.hi - d.exact],
        fmt="none",
        ecolor=INK,
        elinewidth=0.65,
        capsize=1.9,
    )
    ax.set(
        yticks=ys,
        yticklabels=["Estimated timing", "+ Timed mic 0", "+ Any local MCA stream", "+ Target microphone"],
        xlim=(0, 32),
        ylim=(-0.48, 3.5),
        xticks=[0, 8, 16, 24, 32],
        xlabel="Exact transcripts (out of 32)",
    )
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    save(root, f, *ORDER[5])


def main(root):
    for draw in (overview, overlap, participation, geometry, damage, ceiling):
        draw(root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=PACKAGE)
    main(ap.parse_args().output.resolve())
