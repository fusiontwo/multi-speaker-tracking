"""Journal-size vector plates. Each plate carries the dataset, model, endpoint and denominator."""

import os
import re
import textwrap
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1795392000")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from plates import PLATES, DETAILS
from matplotlib.patches import Patch
import numpy as np
from common import BASE, OUT
from derive import csv

FONT_DIR = Path(os.environ.get("PAPER_TIMES_DIR", BASE / ".runtime/observation_fonts"))
for face in ["Times.TTF", "Timesbd.TTF", "Timesi.TTF", "Timesbi.TTF"]:
    font_manager.fontManager.addfont(FONT_DIR / face)
INK, BLUE, GREEN, RUST = "#30434A", "#0072A8", "#008467", "#BC4B1B"
GRID = "#d6dbda"
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#6b7271",
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "paper-observations-times",
        "hatch.linewidth": 0.6,
    }
)
NAMES = {"Community-1": "Community-1", "MCA / NSD": "MCA-DCF-DS (local)"}
MODEL_STYLES = [("Community-1", INK, "o", "-"), ("MCA / NSD", BLUE, "s", "--")]


def page(h):
    return plt.figure(figsize=(7.1, h))


def panel(f, box, letter):
    ax = f.add_axes(box)
    ax.set_gid(letter)
    return ax


def caption(f, label, prose, top, renderer):
    w, h = f.get_size_inches()
    size = 9.3
    normal = font_manager.FontProperties(family="Times New Roman", size=size)
    bold = font_manager.FontProperties(family="Times New Roman", size=size, weight="bold")

    def width(s, font):
        return renderer.get_text_width_height_descent(s, font, False)[0] / f.dpi

    x = 0.028 * w
    right = 0.972 * w
    first = width(label + "  ", bold)
    rows = []
    row = ""
    for word in prose.split():
        trial = (row + " " + word).strip()
        if row and width(trial, normal) + (first if not rows else 0) > right - x:
            rows.append(row)
            row = word
        else:
            row = trial
    rows.append(row)
    for idx, row in enumerate(rows):
        y = top - idx * size * 1.24 / 72
        if idx == 0:
            start = (w - width(row, normal) - first) / 2
            f.text(start / w, y / h, label, fontsize=size, weight="bold", va="top")
            f.text((start + first) / w, y / h, row, fontsize=size, va="top")
        else:
            f.text(0.5, y / h, row, fontsize=size, ha="center", va="top")
    return y - size * 1.28 / 72


def grid(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.tick_params(axis="y" if axis == "x" else "x", length=0)
    if axis == "x":
        ax.spines["left"].set_visible(False)


def export(f, name, folder="figures_main"):
    original = name
    if name in DETAILS:
        name, folder = DETAILS[name], "figures_supplementary"
    dest = OUT / folder / name
    _, _, label, prose = next(row for row in PLATES if row[1] == name)
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in f.axes]
    boxes += [artist.get_window_extent(renderer) for artist in [*f.texts, *f.artists, *f.legends]]
    content = Bbox.union(boxes).transformed(f.dpi_scale_trans.inverted())
    subtitles = {
        "02_failure_landscape": ("A missed interjection", "Activity during missed turns"),
        "03_speaker_coverage": ("Speaker participation", "Matched miss-rate gap"),
        "04_model_comparison": ("LibriCSS · 36 turns", "NOTSOFAR · 61 turns"),
        "05_target_access": ("32 missed turns", "All 64 sampled turns"),
        "06_spatial_conditions": ("PATSE · six simulated rooms", "SpatialNet · LibriCSS"),
        "07_attributed_recovery": ("Speaker attribution in clips", "Recovery on continuous meetings"),
        "S1_spatial_evidence": ("PATSE target quality", "PhaseCoder speaker identification"),
        "S2_microphone_budget": ("Four versus seven microphones", "Oracle runtime budgets"),
        "S3_which_recordings": ("Selected recordings", "Matched-budget recovery"),
    }
    if original in subtitles:
        ypos = content.y0 - 0.075
        for i, (ax, title) in enumerate(zip(f.axes, subtitles[original], strict=True)):
            center = [0.27, 0.77][i]
            f.text(
                center,
                ypos / f.get_figheight(),
                f"({ax.get_gid()})  {title}",
                ha="center",
                va="top",
                fontsize=9.3,
                weight="bold",
            )
        content.y0 = ypos - 0.165
    floor = caption(f, label, prose, content.y0 - 0.13, renderer)
    frame = Bbox.from_extents(0, floor - 0.045, 7.1, content.y1 + 0.09)
    for ext in ["pdf", "svg", "png"]:
        f.savefig(dest.with_suffix("." + ext), dpi=360, facecolor="white", bbox_inches=frame, pad_inches=0)
    svg = dest.with_suffix(".svg")
    s = svg.read_text()
    for i, old in enumerate(dict.fromkeys(re.findall(r'<clipPath id="([^"]+)"', s))):
        s = s.replace(old, f"panel-clip-{i}")
    svg.write_text("\n".join(line.rstrip() for line in s.splitlines()) + "\n")
    plt.close(f)


def landscape():
    f = page(3.65)
    a = panel(f, [0.17, 0.325, 0.26, 0.41], "a")
    interval = csv("08_case_studies/intervals.csv").query("reason=='Masked turn'")
    ex = csv("08_case_studies/examples.csv").query("reason=='Masked turn'").iloc[0]
    rows = [
        ("GT", "Sarah"),
        ("GT", "Beth"),
        ("Estimate", str(int(ex.mapped))),
        ("Estimate", str(int(ex.shown_slot))),
    ]
    ys = [3, 2, 1, 0]
    for (layer, who), y in zip(rows, ys):
        for r in interval[(interval.layer == layer) & (interval.identity == who)].itertuples():
            a.plot(
                [r.start, r.end],
                [y, y],
                color=BLUE if who in ("Sarah", str(int(ex.mapped))) else INK,
                lw=5,
                solid_capstyle="butt",
            )
    a.axvspan(ex.start, ex.end, color="#e9f1f4", zorder=-1)
    a.text((ex.start + ex.end) / 2, 3.26, "“yeah”", ha="center", color=BLUE, fontsize=8.5)
    a.text((ex.start + ex.end) / 2, 1, "no output", va="center", ha="center", fontsize=8.3, color=INK)
    a.axhline(1.5, color=GRID, lw=0.7)
    a.set(
        yticks=ys,
        yticklabels=["Sarah · reference", "Beth · reference", "Sarah · MCA track", "MCA track 1"],
        xlim=(64.4, 65.8),
        ylim=(-0.45, 3.8),
        xticks=[64.5, 65, 65.5],
        xlabel="Time in meeting MTG_32045 (s)",
    )
    a.tick_params(axis="y", length=0, pad=5)
    a.spines["left"].set_visible(False)
    b = panel(f, [0.595, 0.325, 0.356, 0.41], "b")
    bounds = (
        csv("tables/coverage_bounds.csv")
        .query("cut==0.5 and status=='One other slot covers half'")
        .set_index("model")
    )
    cap = (
        csv("tables/protected_capacity.csv")
        .query("denominator=='all misses' and status=='Retiming or reassignment possible'")
        .set_index("model")
    )
    for j, model in enumerate(NAMES):
        for off, val, col, hatch in [
            (0.16, bounds.loc[model, "turns"] / bounds.loc[model, "den"], INK, None),
            (-0.16, cap.loc[model, "value"], GREEN, "///"),
        ]:
            b.barh(
                1 - j + off,
                val * 100,
                0.23,
                color=col if not hatch else "white",
                edgecolor=col,
                hatch=hatch,
                lw=0.9,
            )
            b.text(val * 100 + 1.5, 1 - j + off, f"{val:.1%}", va="center", size=8.3, color=col)
    b.set(
        yticks=[1, 0],
        yticklabels=["Community-1\n9,000 misses", "MCA-DCF-DS\n11,768 misses"],
        xlim=(0, 114),
        ylim=(-0.48, 1.45),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Share of each model’s missed turns (%)",
    )
    grid(b)
    f.legend(
        handles=[
            Patch(fc=INK, label="Another track covers the turn"),
            Patch(fc="white", ec=GREEN, hatch="///", label="Free track time (reference identities)"),
        ],
        loc="center right",
        bbox_to_anchor=(0.974, 0.18),
        borderaxespad=0,
        ncol=2,
        fontsize=8.2,
        columnspacing=1.5,
        handlelength=1.4,
    )
    export(f, "02_failure_landscape")


def coverage():
    f = page(3.5)
    a = panel(f, [0.103, 0.325, 0.35, 0.42], "a")
    d = csv("02_speaker_coverage/strata.csv").query("factor=='activity_bin' and metric=='miss'")
    b = panel(f, [0.654, 0.325, 0.304, 0.42], "b")
    ctrl = csv("02_speaker_coverage/controlled.csv")
    for j, (model, col, marker, ls) in enumerate(MODEL_STYLES):
        v = d[d.model == model].sort_values("level")
        y = v.value.to_numpy() * 100
        a.errorbar(
            np.arange(4) + [-0.037, 0.037][j],
            y,
            yerr=[y - v.lo * 100, v.hi * 100 - y],
            color=col,
            fmt=marker,
            ls=ls,
            mfc="white" if j else col,
            ms=4,
            capsize=2,
            lw=1.3,
            label=NAMES[model],
        )
        r = ctrl[(ctrl.model == model) & ctrl.contrast.str.startswith("Q1 minus")].iloc[0]
        b.errorbar(
            r.value * 100,
            1 - j,
            xerr=[[100 * (r.value - r.lo)], [100 * (r.hi - r.value)]],
            fmt=marker,
            ms=5,
            color=col,
            mfc="white" if j else col,
            capsize=3,
            lw=1.5,
        )
        b.text(
            r.value * 100,
            1 - j + 0.15,
            f"+{r.value * 100:.1f} pp",
            ha="center",
            weight="bold",
            size=8.5,
            color=col,
        )
    a.set(
        xticks=range(4),
        xticklabels=["Least", "2nd", "3rd", "Most"],
        xlabel="Speaker talking-time quartile in meeting",
        ylabel="Reference turns missed (%)",
        ylim=(0, 85),
        yticks=[0, 20, 40, 60, 80],
        xlim=(-0.25, 3.25),
    )
    grid(a, "y")
    a.legend(loc="lower left", fontsize=7.7, labelspacing=0.15)
    b.set(
        yticks=[1, 0],
        yticklabels=["Community-1", "MCA-DCF-DS\n(local)"],
        ylim=(-0.45, 1.55),
        xticks=[0, 5, 10, 15, 20, 25],
        xlim=(0, 26),
        xlabel="Adjusted miss-rate gap (percentage points)",
    )
    grid(b)
    export(f, "03_speaker_coverage")


def matched():
    f = page(3.56)
    v = csv("tables/complementarity.csv")
    for i, (dataset, label, box) in enumerate(
        [
            ("libricss", "LibriCSS", [0.18, 0.34, 0.305, 0.36]),
            ("notsofar", "NOTSOFAR", [0.68, 0.34, 0.29, 0.36]),
        ]
    ):
        ax = panel(f, box, "ab"[i])
        g = v[v.dataset == dataset].set_index("action")
        for y, model in zip([2, 1, 0], ["mca", "spatialnet", "arraydps"]):
            r = g.loc[model]
            ax.barh(y, r.gain, 0.37, color=BLUE)
            ax.barh(y, -r.damage, 0.37, color="white", hatch="////", edgecolor=RUST, lw=0.9)
            ax.text(r.gain + 0.45, y, str(int(r.gain)), color=BLUE, ha="left", va="center", fontsize=9)
            ax.text(
                -r.damage - 0.45, y, str(int(r.damage)), color=RUST, ha="right", va="center", fontsize=9
            )
        ax.axvline(0, lw=0.7, color=INK)
        ax.set(
            xlim=(-8, 17.6),
            ylim=(-0.55, 2.55),
            yticks=[2, 1, 0],
            yticklabels=["MCA-DCF-DS (local)", "SpatialNet", "ArrayDPS"],
            xticks=[-5, 0, 5, 10, 15],
            xticklabels=["5", "0", "5", "10", "15"],
            xlabel=f"Lost  ←  {label} turns  →  Gained",
        )
        grid(ax)
    export(f, "04_model_comparison")


def target():
    f = page(3.78)
    d = csv("tables/timing_target.csv")
    a = panel(f, [0.237, 0.32, 0.22, 0.43], "a")
    r = d.query("stratum=='inadequate'").set_index("action")
    keys = ["Estimated RTTM", "Keep or timed raw", "Also any MCA slot", "Also target wearable"]
    for y, k in enumerate(keys[::-1]):
        row = r.loc[k]
        val = row["count"]
        a.plot([0, val], [y, y], color="#c4d1d6", lw=2)
        a.errorbar(
            val,
            y,
            xerr=[[(row.value - row.lo) * 32], [(row.hi - row.value) * 32]],
            fmt="D" if k != "Estimated RTTM" else "s",
            color=GREEN if k != "Estimated RTTM" else INK,
            capsize=2,
            ms=4,
        )
        a.text(val, y + 0.18, str(int(val)), ha="center", fontsize=8.4, weight="bold")
    a.set(
        yticks=range(4),
        yticklabels=[
            "Add target’s wearable mic",
            "Add any MCA stream",
            "Add mic 0, true timing",
            "Current MCA output",
        ],
        xticks=[0, 8, 16, 24, 32],
        xlim=(-1, 33),
        ylim=(-0.48, 3.55),
        xlabel="Turns with exact words (of 32)",
    )
    grid(a)
    b = panel(f, [0.69, 0.32, 0.275, 0.43], "b")
    r = d.query("stratum=='all'").set_index("action")
    for y, k in enumerate(["Target wearable", "Timed best slot", "Timed mapped slot", "Timed raw mic"]):
        row = r.loc[k]
        for delta, key, col, marker in [(0.13, "gain", BLUE, "o"), (-0.13, "damage", RUST, "x")]:
            val = row[key]
            b.plot([0, val], [y + delta] * 2, color=GRID, lw=0.85)
            b.plot(val, y + delta, marker, color=col, ms=4.5)
            b.text(val + 1.5, y + delta, str(int(val)), va="center", fontsize=8, color=col)
    b.set(
        yticks=range(4),
        yticklabels=["Target’s wearable mic", "Best MCA stream", "Mapped MCA stream", "Mic 0"],
        xlim=(-1, 41),
        ylim=(-0.5, 3.55),
        xticks=[0, 10, 20, 30, 40],
        xlabel="Exact transcripts gained or lost (count)",
    )
    grid(b)
    f.legend(
        handles=[
            Line2D([], [], ls="", marker="o", color=BLUE, label="Gained"),
            Line2D([], [], ls="", marker="x", color=RUST, label="Lost"),
        ],
        loc="center",
        bbox_to_anchor=(0.83, 0.195),
        ncol=2,
        columnspacing=1.1,
        handletextpad=0.2,
    )
    export(f, "05_target_access")


def overview():
    f = page(4.6)
    data = csv("tables/six_baselines.csv")
    heads = [
        "Baseline and output",
        "Dataset, condition and measured result",
        "Shared 61 turns",
        "Remaining limitation",
    ]
    xpos = [0.027, 0.254, 0.594, 0.75]
    for x, title in zip(xpos, heads):
        f.text(x, 0.808, title, weight="bold", fontsize=8.6)
    for i, r in enumerate(data.itertuples()):
        y = 0.763 - i * 0.096
        f.add_artist(
            Line2D(
                [0.027, 0.973],
                [y + 0.023] * 2,
                transform=f.transFigure,
                color=INK if i == 0 else GRID,
                lw=0.72 if i == 0 else 0.48,
            )
        )
        f.text(xpos[0], y, r.model, weight="bold", size=9.45, va="top")
        f.text(
            xpos[0], y - 0.03, "\n".join(textwrap.wrap(r.output, 31)), size=8, va="top", linespacing=0.98
        )
        f.text(xpos[1], y, r.native_condition, size=8.15, va="top")
        f.text(xpos[1], y - 0.036, r.measurement, size=8.15, va="top")
        f.text(
            xpos[2],
            y,
            r.shared_turn_support.replace(" · covered", " covered"),
            size=8.6,
            va="top",
            linespacing=1.15,
        )
        f.text(
            xpos[3], y, "\n".join(textwrap.wrap(r.interpretation, 29)), size=8.1, va="top", linespacing=1.20
        )
    export(f, "six_baselines", "tables")


if __name__ == "__main__":
    overview()
    landscape()
    coverage()
    matched()
    target()
