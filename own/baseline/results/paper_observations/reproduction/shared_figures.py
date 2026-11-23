"""Six systems on one set of NOTSOFAR turn boundaries; no shared cross-task score."""

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import SEED, save, ratio
from derive import csv
from graphics import BLUE, GREEN, INK, RUST, GRID, export, grid, page
from shared_cohort import ACTIONS, TRACKS, NAMES

EVIDENCE = "05_model_complementarity/"
FAMILIES = [ACTIONS, TRACKS, ["phase"]]
LABELS = ["Exact transcript", "Correct speaker track", "Any azimuth response"]


def subtitle(f, x, y, s):
    f.text(x, y, s, ha="center", va="top", weight="bold", size=9.4)


def passed(d, key):
    if key in ACTIONS or key == "raw":
        return d[key].eq(0)
    column = "phase_peak" if key == "phase" else key
    return d[column].ge(0.5 - 1e-8)


def matrix(d):
    f = page(3.1)
    d = d.sort_values(["case", "start", "end", "utterance_id"]).reset_index(drop=True)
    labels = [
        "Mic 0 words",
        *[NAMES[k] + " words" for k in ACTIONS],
        *[NAMES[k] + " track" for k in TRACKS],
        "PhaseCoder bearing",
    ]
    M = np.stack([passed(d, k) for k in ["raw", *ACTIONS, *TRACKS, "phase"]])
    # One vector rectangle per cell; white lines separate recording boundaries.
    groups = d.groupby("case", sort=False).size()
    ax = f.add_axes([0.21, 0.34, 0.50, 0.49])
    ax.pcolormesh(
        np.arange(len(d) + 1),
        np.arange(9),
        M,
        cmap=ListedColormap(["#ebeeed", BLUE]),
        vmin=0,
        vmax=1,
        edgecolors="none",
        rasterized=False,
    )
    ax.set(
        ylim=(8, 0),
        yticks=np.arange(8) + 0.5,
        yticklabels=labels,
        xticks=[0.5, 14.5, 29.5, 44.5, 60.5],
        xticklabels=[1, 15, 30, 45, 61],
        xlabel="Reference turn in recording order",
    )
    for boundary in groups.cumsum().iloc[:-1]:
        ax.axvline(boundary, color="white", lw=0.85)
    for boundary in [5, 7]:
        ax.axhline(boundary, color="white", lw=2.1)
    ax.tick_params(axis="y", length=0)
    subtitle(f, 0.46, 0.12, "(a)  Which turns meet each criterion?")
    b = f.add_axes([0.78, 0.34, 0.17, 0.49])
    b.barh(np.arange(8) + 0.5, M.sum(axis=1), height=0.57, color=BLUE)
    b.set(ylim=(8, 0), xlim=(0, len(d)), yticks=[], xticks=[0, 30, 60], xlabel="Turns (count)")
    grid(b)
    subtitle(f, 0.862, 0.12, "(b)  Total")
    leg = f.add_axes([0.15, 0.86, 0.80, 0.07])
    leg.axis("off")
    leg.legend(
        handles=[
            Patch(facecolor=BLUE, label="Criterion met"),
            Patch(facecolor="#ebeeed", edgecolor=GRID, label="Criterion missed"),
        ],
        loc="center",
        ncol=2,
    )
    export(f, "02_turn_evidence")


def paired_rows(d):
    rows = []
    for family, models in enumerate(FAMILIES):
        for k in models:
            current = passed(d, k)
            for condition, select in [
                ("<50% overlap", d.overlap < 0.5 - 1e-8),
                ("≥50% overlap", d.overlap >= 0.5 - 1e-8),
            ]:
                g = d[select].assign(hit=current[select])
                rows.append(
                    dict(
                        plate="overlap",
                        family=family,
                        model=k,
                        condition=condition,
                        hits=int(g.hit.sum()),
                        **ratio(g, "hit", cluster="session"),
                    )
                )
            if family == 0:
                loose = d[k].le(0.5 * d.words)
                strict = current
                base = passed(d, "raw")
            else:
                loose = current
                strict = d["phase_peak" if k == "phase" else k].ge(0.95 - 1e-8)
                base = passed(d, "community") if family == 1 else d.phase_raw.ge(0.5 - 1e-8)
            for condition, hit in [
                ("Lenient", loose),
                ("Strict", strict),
                ("Gain", current & ~base),
                ("Loss", ~current & base),
            ]:
                rows.append(
                    dict(
                        plate="rule" if condition in ["Lenient", "Strict"] else "change",
                        family=family,
                        model=k,
                        condition=condition,
                        hits=int(hit.sum()),
                        **ratio(d.assign(hit=hit), "hit", cluster="session"),
                    )
                )
    table = pd.DataFrame(rows)
    save(table, "tables/shared_contrasts.csv")
    # Jointly resample whole meetings so the same draw weights both overlap strata.
    contrasts = []
    for k in [*ACTIONS, *TRACKS, "phase"]:
        unit = (
            d.assign(high=d.overlap.ge(0.5 - 1e-8), hit=passed(d, k))
            .groupby(["session", "high"])
            .hit.agg(["sum", "size"])
        )
        wide = unit.unstack(fill_value=0).reindex(
            columns=pd.MultiIndex.from_product([["sum", "size"], [False, True]])
        )
        v = wide.to_numpy()
        draw = np.random.default_rng(SEED).integers(0, len(v), (2000, len(v)))
        samples = v[draw].sum(axis=1)
        samples = samples[(samples[:, 2] > 0) & (samples[:, 3] > 0)]

        def contrast(total):
            return 100 * (total[..., 1] / total[..., 3] - total[..., 0] / total[..., 2])

        lo, hi = np.quantile(contrast(samples), [0.025, 0.975])
        contrasts.append(
            dict(
                model=k,
                meetings=len(v),
                lower_n=int(v[:, 2].sum()),
                higher_n=int(v[:, 3].sum()),
                higher_minus_lower_pp=contrast(v.sum(axis=0)),
                lo_pp=lo,
                hi_pp=hi,
                valid_draws=len(samples),
            )
        )
    save(pd.DataFrame(contrasts), "tables/shared_overlap_difference.csv")
    return table


def pairs(t, plate, filename, caption, xlabel):
    f = page(3.25)
    boxes = [(0.18, 0.34, 0.265, 0.46), (0.61, 0.65, 0.34, 0.17), (0.61, 0.27, 0.34, 0.10)]
    subtitles = [(0.30, 0.155), (0.765, 0.49), (0.765, 0.115)]
    tags = t[t.plate == plate].condition.drop_duplicates().tolist()
    palette = [GREEN, RUST] if plate == "change" else [INK, BLUE]
    handles = []
    for j, (tag, color, marker) in enumerate(zip(tags, palette, ["o", "s"], strict=True)):
        handles.append(
            Line2D(
                [], [], ls="", marker=marker, ms=4.5, mec=color, mfc="white" if j == 0 else color, label=tag
            )
        )
    f.legend(handles=handles, loc="center", bbox_to_anchor=(0.52, 0.959), ncol=2, columnspacing=1.8)
    for i, models in enumerate(FAMILIES):
        ax = f.add_axes(boxes[i])
        tick = np.arange(len(models))[::-1]
        for j, (tag, col, mark) in enumerate(zip(tags, palette, ["o", "s"], strict=True)):
            r = t[(t.plate == plate) & (t.family == i) & (t.condition == tag)].set_index("model").loc[models]
            y = tick + (0.14 if j == 0 else -0.14)
            if plate == "change":
                x = r.hits.to_numpy()
            else:
                x = r.value.to_numpy() * 100
                ax.hlines(y, r.lo * 100, r.hi * 100, color=col, lw=0.85)
            ax.scatter(
                x, y, s=27, facecolor="white" if j == 0 else col, edgecolor=col, marker=mark, zorder=3, lw=1
            )
        if plate == "change":
            top = max(5, int(np.ceil(t[t.plate == plate].hits.max() / 5)) * 5)
            ticks = list(range(0, top + 1, 5 if top <= 20 else 10))
            if ticks[-1] != top:
                ticks.append(top)
        else:
            top = 100
            ticks = [0, 50, 100]
        ax.set(
            xlim=(-top * 0.035, top * 1.035),
            ylim=(-0.53, len(models) - 0.48),
            yticks=tick,
            yticklabels=[NAMES[m] for m in models],
            xticks=ticks,
            xlabel=xlabel,
        )
        ax.tick_params(axis="x", labelsize=8.3, pad=1)
        ax.xaxis.labelpad = 1.4
        grid(ax)
        subtitle(f, *subtitles[i], f"({'abc'[i]})  {caption[i]}")
    export(f, filename)


def two_speakers(d, frames):
    rows = []
    for fam, models in enumerate(FAMILIES[:2]):
        for k in models:
            for case, g in d.groupby("case"):
                r = passed(g, k).groupby(g.speaker).all()
                assert len(r) == 2
                rows.append(dict(family=fam, model=k, case=case, complete=int(r.sum())))
    z = pd.DataFrame(rows)
    save(z, "tables/shared_complete_speakers.csv")
    f = page(3.2)
    bottom = 0.33
    axes = [
        f.add_axes([0.085, bottom, 0.36, 0.46]),
        f.add_axes([0.58, bottom, 0.15, 0.46]),
        f.add_axes([0.845, bottom, 0.10, 0.46]),
    ]
    counts = [
        z[z.family == j]
        .groupby(["model", "complete"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[0, 1, 2], fill_value=0)
        for j in [0, 1]
    ]
    # Fractions of actual overlap time, including subframe boundaries.
    duration = frames.groupby(frames.peak_bin.ne(37)).overlap.sum().reindex([False, True], fill_value=0)
    counts.append(pd.DataFrame([[duration.iloc[0], duration.iloc[1], 0]], columns=[0, 1, 2], index=["phase"]))
    for j, (ax, models, c) in enumerate(zip(axes, FAMILIES, counts, strict=True)):
        c = c.loc[models]
        base = np.zeros(len(c))
        for n, color, hatch in [(0, "white", "///"), (1, BLUE, None), (2, GREEN, "..")]:
            v = c[n] / c.sum(axis=1) * 100
            ax.bar(
                range(len(c)),
                v,
                0.56,
                bottom=base,
                color=color,
                edgecolor=INK if n == 0 else "white",
                lw=0.6,
                hatch=hatch,
            )
            base += v.to_numpy()
        ax.set(
            xticks=range(len(c)),
            xticklabels=[
                {"mca": "MCA-\nDCF-DS", "mca_track": "MCA-\nDCF-DS", "beyond": "Beyond\nDER"}.get(k, NAMES[k])
                for k in models
            ],
            ylim=(0, 100),
            yticks=[0, 50, 100],
        )
        ax.tick_params(axis="x", length=0, labelsize=8)
        if j != 1:
            ax.set_ylabel("Clips (%)" if j == 0 else "Overlap time (%)")
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.5, color=GRID)
    f.legend(
        handles=[
            Patch(facecolor="white", edgecolor=INK, hatch="///", label="Zero"),
            Patch(facecolor=BLUE, label="One"),
            Patch(facecolor=GREEN, hatch="..", label="Two"),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=3,
    )
    for x, label in [
        (0.265, "(a)  Speakers with exact words"),
        (0.634, "(b)  Speakers tracked"),
        (0.898, "(c)  Bearings"),
    ]:
        subtitle(f, x, 0.15, label)
    export(f, "05_two_speakers")


def example(d, intervals, frames):
    g = d[d.case == d.case.min()].copy()
    who = sorted(g.speaker.unique())
    f = page(3.48)
    a = f.add_axes([0.107, 0.32, 0.292, 0.43])
    q = g.groupby("speaker")[ACTIONS].sum().loc[who]
    for j, (sp, c) in enumerate(zip(who, [BLUE, INK], strict=True)):
        a.bar(
            np.arange(4) + (j - 0.5) * 0.34,
            q.loc[sp],
            0.31,
            color="white" if j else c,
            edgecolor=c,
            hatch="///" if j else None,
            label=sp,
            lw=0.8,
        )
    a.set(
        xticks=np.arange(4),
        xticklabels=["SpatialNet", "MCA-\nDCF-DS", "ArrayDPS", "PATSE"],
        ylabel="Word edits (count)",
    )
    a.tick_params(axis="x", length=0, labelsize=7.8)
    from matplotlib.ticker import MaxNLocator

    a.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8)
    grid(a, "y")
    b = f.add_axes([0.62, 0.32, 0.34, 0.49])
    case = int(g.case.iloc[0])
    fr = frames[frames.case == case]
    start = fr.start.min()
    ii = intervals[intervals.case.eq(case)]
    row = ["Reference", "mca_track", "beyond"]
    for j, k in enumerate(row):
        for l, (v, color) in enumerate(zip(who, [BLUE, INK], strict=True)):
            for r in ii[(ii.row == k) & (ii.speaker == v)].itertuples():
                b.hlines(6 - 2 * j - l, r.start - start, r.end - start, lw=3.4, color=color, capstyle="butt")
    for r in fr.itertuples():
        if r.peak_bin != 37:
            b.hlines(0, r.start - start, r.end - start, lw=3.4, color=GREEN, capstyle="butt")
    for y in [0.5, 2.5, 4.5]:
        b.axhline(y, color=GRID, lw=0.5)
    b.set(
        xlim=(0, 4),
        ylim=(-0.5, 6.7),
        yticks=[5.5, 3.5, 1.5, 0],
        yticklabels=["Reference", "MCA-DCF-DS", "Beyond DER", "PhaseCoder"],
        xticks=range(5),
        xlabel="Time from clip start (s)",
    )
    b.tick_params(axis="y", length=0)
    subtitle(f, 0.24, 0.145, "(a)  Edits by reference speaker")
    subtitle(f, 0.76, 0.145, "(b)  Speaker activity and bearing output")
    export(f, "07_meeting_example")


def main():
    d = csv(EVIDENCE + "shared_turns.csv.gz")
    frames = csv(EVIDENCE + "shared_frames.csv.gz")
    intervals = csv(EVIDENCE + "shared_intervals.csv.gz")
    matrix(d)
    t = paired_rows(d)
    pairs(t, "overlap", "03_overlap", LABELS, "Turns (%)")
    pairs(
        t,
        "change",
        "04_recovery_damage",
        ["Exact words vs mic 0", "Tracks vs Community-1", "Bearing after peak gain"],
        "Turns (count)",
    )
    two_speakers(d, frames)
    pairs(
        t,
        "rule",
        "06_scoring_rule",
        ["Word error ≤50% or zero", "Track ≥50% or ≥95%", "Bearing ≥50% or ≥95%"],
        "Turns (%)",
    )
    example(d, intervals, frames)


if __name__ == "__main__":
    main()
