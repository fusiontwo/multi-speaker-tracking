"""Print assets from the audit CSVs. Run in the existing invention-docs environment."""

from .names import NAMES
import csv
import os
from pathlib import Path
import numpy as np
import pymupdf as pdf
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "figures"
D = ROOT / "logs/three_models/analysis"
if os.getenv("ARRAY8_PUBLIC"):
    D = D.with_name("public_analysis")
    F = F / "public"
F = Path(os.getenv("ARRAY8_FIGURES", F))
TIMES = Path(
    os.getenv("ARRAY8_TIMES", Path.home() / ".cache/proposal-figure-work/20261210")
)
for f in ["Times.TTF", "Timesbd.TTF"]:
    if (TIMES / f).exists():
        fontManager.addfont(str(TIMES / f))
for weight in ["normal", "bold"]:
    font = findfont(
        FontProperties(family="Times New Roman", weight=weight),
        fallback_to_default=False,
    )
    assert FontProperties(fname=font).get_name() == "Times New Roman"
mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 8.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 0.8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "array8v3",
        "legend.frameon": False,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    }
)
S = list(NAMES)
LABEL = list(NAMES.values())
C = ["#175E98", "#BD580E", "#0B7964"]
RED = "#AA2026"
W = 507.6
exports = []


def read(key):
    with (D / (key + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerows(rows)


def canvas(h, w=W):
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis("off")
    return ax


def txt(ax, x, y, v, sz=8.5, b=False, ha="center", c="black", **kw):
    return ax.text(
        x,
        y,
        v,
        ha=ha,
        va="center",
        fontsize=sz,
        fontweight="bold" if b else "normal",
        color=c,
        **kw,
    )


def line(ax, x, y, a, b, col="k", ls="-", lw=0.8):
    ax.plot([x, a], [y, b], ls=ls, color=col, lw=lw, solid_capstyle="butt")


def rect(ax, x, y, w, h, col="k", fill="white", ls="-"):
    ax.add_patch(
        Rectangle((x, y), w, h, edgecolor=col, facecolor=fill, linewidth=0.8, ls=ls)
    )


def export(fig, folder, name):
    out = F / folder
    out.mkdir(exist_ok=True, parents=True)
    p = out / name
    fig.savefig(p.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(p.with_suffix(".svg"))
    plt.close(fig)
    doc = pdf.open(p.with_suffix(".pdf"))
    page = doc[0]
    fonts = page.get_fonts()
    assert fonts and all("TimesNewRoman" in t[3] and t[0] for t in fonts), fonts
    svg = (
        "\n".join(
            line.rstrip() for line in p.with_suffix(".svg").read_text().splitlines()
        )
        + "\n"
    )
    p.with_suffix(".svg").write_text(svg)
    assert "<text" in svg and "Times New Roman" in svg
    boxes = [w[:4] for w in page.get_text("words")]
    assert all(
        a >= -0.5
        and b >= -0.5
        and c < page.rect.width + 0.5
        and d < page.rect.height + 0.5
        for a, b, c, d in boxes
    ), p
    page.get_pixmap(dpi=360).save(p.with_suffix(".png"))
    exports.append(p)
    print(name, round(page.rect.width), round(page.rect.height), flush=True)


MARK = ["o", "s", "^"]


def legend(fig):
    fig.legend(
        [
            Line2D([], [], marker=m, color=c, linestyle="none", markersize=5)
            for c, m in zip(C, MARK)
        ],
        LABEL,
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
        ncol=3,
        handlelength=1,
        handletextpad=0.3,
        columnspacing=2.5,
    )


def charts():
    data = [
        q
        for q in read("embedding")
        if q["subset"] == "base" and q["scope"] == "all" and float(q["gap_s"]) == 2.4
    ]
    sessions = list(dict.fromkeys(q["session"] for q in data))
    if len(sessions) == 6:
        fig = plt.figure(figsize=(W / 72, 2.8))
        ax = fig.add_axes([0.207, 0.16, 0.77, 0.73])
        legend(fig)
        ax.axvline(0.5, color="black", lw=0.7, ls="--")
        names = ["MTSD dis", "MTSD pre", "AMI", "NOTSOFAR-1", "LibriCSS", "LOCATA"]
        for i, s in enumerate(sessions):
            qs = [q for q in data if q["session"] == s]
            assert len({q["dyads"] for q in qs}) == 1
            names[i] += f"  ({qs[0]['dyads']})"
            for q in qs:
                j = LABEL.index(q["branch"])
                y = 5 - i + (1 - j) * 0.25
                ax.plot(
                    [float(q["p10"]), float(q["p90"])],
                    [y, y],
                    c=C[j],
                    lw=1.1,
                    ls=["-", "--", "-."][j],
                )
                ax.plot(float(q["mean_auc"]), y, MARK[j], ms=4.3, c=C[j])
        ax.set(
            ylim=(-0.55, 5.55),
            xlim=(0.34, 1.014),
            xticks=np.arange(0.4, 1.01, 0.1),
            yticks=range(5, -1, -1),
            xlabel="Same-speaker ROC AUC",
        )
        ax.set_yticklabels(names)
        export(fig, "modal_comparison", "01_embedding_auc")
        pairs = read("delay_vs_auc")
        fig = plt.figure(figsize=(3.49, 2.32))
        ax = fig.add_axes([0.17, 0.2, 0.81, 0.665])
        ax.axhline(0.5, color="black", ls="--", lw=0.7)
        for j, s in enumerate(sessions[:2]):
            qs = [q for q in pairs if q["session"] == s]
            assert len(qs) == 55
            ax.scatter(
                [float(q["gap_samples"]) for q in qs],
                [float(q["auc"]) for q in qs],
                marker=["o", "^"][j],
                s=14,
                edgecolor=C[0],
                facecolor=("none" if j else C[0]),
                linewidth=0.75,
                label=["dis", "pre"][j] + " (55 pairs)",
            )
        ax.set(
            xlabel="Absolute delay difference (samples at 16 kHz)",
            ylabel="Same-speaker ROC AUC",
            ylim=(0.25, 1.025),
            yticks=[0.3, 0.5, 0.7, 0.9, 1],
        )
        ax.legend(
            ncol=2,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.99),
            handlelength=1,
            handletextpad=0.3,
            borderpad=0.1,
        )
        export(fig, "spatial", "02_delay_auc")
    pairs = [q for q in read("pooled_pairs") if q["subset"] == "combined"]
    conditions = {
        "short": "Short",
        "long": "Long",
        "switch": "After change",
        "return": "Return",
        "single": "Single",
        "overlap": "Overlap",
        "silence": "Silence",
    }
    fig = plt.figure(figsize=(W / 72, 2.5))
    legend(fig)
    for i, base in enumerate(LABEL):
        ax = fig.add_axes([0.129 + 0.294 * i, 0.198, 0.26, 0.59])
        ax.set_title(base, fontsize=8.6, fontweight="bold", color=C[i], pad=5)
        for j, other in enumerate(LABEL):
            if j == i:
                continue
            for t, cond in enumerate(conditions):
                q = next(
                    (
                        q
                        for q in pairs
                        if q["condition"] == cond and {base, other} == {q["A"], q["B"]}
                    ),
                    None,
                )
                if q is None:
                    continue
                v = q[
                    "B_given_A_wrong_pct" if q["A"] == base else "A_given_B_wrong_pct"
                ]
                if v:
                    ax.plot(
                        float(v),
                        6 - t + (0.215 if j == min(set(range(3)) - {i}) else -0.215),
                        MARK[j],
                        ms=4.3,
                        c=C[j],
                    )
        ax.set(
            yticks=range(6, -1, -1),
            xlim=(-4, 104),
            xticks=range(0, 101, 25),
            ylim=(-0.55, 6.55),
        )
        ax.set_yticklabels(list(conditions.values()) if not i else [""] * 7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", ls=":", color="0.75", lw=0.55)
    fig.text(
        0.55,
        0.026,
        "Frames correct for the marked model among errors of the model above each panel (%)",
        ha="center",
        fontsize=8.5,
    )
    export(fig, "modal_comparison", "03_complementarity")


def duration(sec):
    hundredths = round(float(sec) * 100)
    return f"{hundredths // 6000:02d}:{hundredths % 6000 / 100:05.2f}"


def tables():
    from .tables import draw_tables

    draw_tables(read, write, canvas, txt, line, export, F, C, LABEL, W, duration)


def architecture(i):
    from .architecture import diagram

    diagram(i, canvas, txt, export, C, LABEL)


def cases():
    from .cases import panels

    if (D / "cases.csv").exists():
        panels(read("cases"), canvas, txt, line, rect, export, C, LABEL, W)


if __name__ == "__main__":
    charts()
    tables()
    cases()
    for i in range(3):
        architecture(i)
