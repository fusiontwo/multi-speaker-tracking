"""One PDF/SVG per result. Read only recorded values, using Times New Roman."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/array8_mpl")
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

FIG = Path(__file__).resolve().parents[1]
RUN = FIG.parent / "logs/phase_only"
DATA = RUN / "analysis"
FONT = Path(
    os.getenv("ARRAY8_TIMES", Path.home() / ".cache/proposal-figure-work/20261210")
)
for path in [FONT / "Times.TTF", FONT / "Timesbd.TTF"]:
    if path.exists():
        fontManager.addfont(str(path))
for weight in ["normal", "bold"]:
    file = findfont(
        FontProperties(family="Times New Roman", weight=weight),
        fallback_to_default=False,
    )
    assert FontProperties(fname=file).get_name() == "Times New Roman"
    print(weight, file)
mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "black",
        "axes.labelpad": 2,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "legend.handletextpad": 0.35,
        "legend.borderaxespad": 0,
        "legend.columnspacing": 0.95,
        "legend.handlelength": 1.25,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "svg.hashsalt": "array8",
        "lines.linewidth": 0.8,
    }
)
PALETTES = [["#175E98", "#BD580E", "#0B7964"], ["#3D519F", "#A34671", "#147D88"]]
SESSIONS = {
    "01_00015_dis": "MTSD dis",
    "01_00007_pre": "MTSD pre",
    "ES2004a": "AMI",
    "MTG_32110": "NOTSOFAR-1",
    "OV20_session0": "LibriCSS",
    "task6_recording1": "LOCATA",
}
SERIES = ["spatial", "acoustic", "context"]
SHAPES = ["o", "s", "^"]
CHANCE = "#B42228"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def export(fig, folder, key):
    directory = OUT / folder
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(
            directory / (key + "." + ext), metadata={"Creator": "Array8 EncoderLab"}
        )
    plt.close(fig)
    path = directory / (key + ".pdf")
    fonts = subprocess.check_output(["pdffonts", path], text=True).splitlines()[2:]
    assert fonts and all("TimesNewRoman" in line and "yes" in line for line in fonts), (
        fonts
    )
    subprocess.run(
        [
            "pdftoppm",
            "-scale-to",
            "1500" if "case" in key else "880",
            "-singlefile",
            "-png",
            str(path),
            str(directory / key),
        ],
        check=True,
    )


def axes(height, labels, ylim=None):
    fig = plt.figure(figsize=(3.49, height))
    ax = fig.add_axes([0.242, 0.36 / height, 0.727, 1 - 0.62 / height])
    ax.set_ylim(ylim or (-0.5, len(labels) - 0.5))
    ax.set_yticks(range(len(labels)), labels[::-1])
    ax.tick_params(axis="y", length=0, pad=4)
    for y in np.arange(0.5, len(labels) - 0.5):
        ax.axhline(y, color="#DADADA", lw=0.42, zorder=0)
    ax.set_axisbelow(True)
    return fig, ax


def probe():
    rows = read(DATA / "pair_auc.csv")
    keys = [
        s
        for s in SESSIONS
        if any(r["session"] == s and r["branch"] == "context" for r in rows)
    ]
    if not PARTIAL:
        assert len(keys) == 6
    fig, ax = axes(0.67 + 0.40 * len(keys), [SESSIONS[k] for k in keys])
    ax.set_xlim(0.385, 1.019)
    ax.set_xticks(np.arange(0.4, 1.01, 0.1), [f"{i / 10:.1f}" for i in range(4, 11)])
    ax.set_xlabel("Same-speaker ROC AUC")
    ax.axvline(0.5, ls=(0, (2.5, 2)), color=CHANCE, lw=0.85, zorder=0)
    for j, k in enumerate(SERIES):
        for y, s in enumerate(keys[::-1]):
            values = np.array(
                [
                    float(r["auc"])
                    for r in rows
                    if r["session"] == s and r["branch"] == k
                ]
            )
            assert len(values)
            lo, hi = np.quantile(values, [0.1, 0.9])
            pos = y + (0.245 - j * 0.245)
            ax.plot([lo, hi], [pos, pos], color=C[j], lw=1.15, solid_capstyle="round")
            ax.plot(values.mean(), pos, SHAPES[j], color=C[j], ms=4.4, mew=0.4)
    ax.legend(
        handles=[
            Line2D([], [], ls="", marker=m, ms=4.7, color=c, label=l)
            for c, m, l in zip(C, SHAPES, ["Spatial", "Acoustic", "Context"])
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        bbox_transform=fig.transFigure,
        ncol=3,
    )
    export(fig, "modal_comparison", "01_embedding_auc")


def distance():
    rows = read(DATA / "delay_vs_auc.csv")
    assert PARTIAL or len(rows) == 110
    fig = plt.figure(figsize=(3.49, 2.16))
    ax = fig.add_axes([0.142, 0.175, 0.833, 0.697])
    ax.set_xlim(-1.5, 52)
    ax.set_ylim(0.46, 1.02)
    ax.set_xticks(range(0, 51, 10))
    ax.set_yticks(np.arange(0.5, 1.01, 0.1))
    ax.set_xlabel("Absolute difference in array delay (samples)")
    ax.set_ylabel("Spatial ROC AUC")
    ax.axhline(0.5, ls=(0, (2.5, 2)), color=CHANCE, lw=0.8)
    for key, marker, label, fc in [
        ("01_00015_dis", "o", "MTSD dis", C[0]),
        ("01_00007_pre", "^", "MTSD pre", "white"),
    ]:
        pts = [
            (float(r["gap_samples"]), float(r["auc"]))
            for r in rows
            if r["session"] == key
        ]
        if not pts:
            continue
        x, y = np.array(pts).T
        assert max(x) <= 51 and min(y) > 0.46
        ax.plot(
            x, y, marker, ms=3.25, markerfacecolor=fc, mew=0.75, color=C[0], label=label
        )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.54, 0.988),
        bbox_transform=fig.transFigure,
        ncol=2,
    )
    export(fig, "spatial", "02_delay_separation")


def cache():
    records = read(DATA / "metrics.csv")
    original = {
        r["session"]: float(r["der_pct"]) for r in read(DATA / "native_context_der.csv")
    }
    modified = {
        r["session"]: float(r["der_pct"])
        for r in records
        if r["branch"] == "context" and r["der_pct"]
    }
    keys = [s for s in SESSIONS if s in original]
    assert PARTIAL or len(keys) == 6
    fig, ax = axes(0.66 + 0.265 * len(keys), [SESSIONS[k] for k in keys])
    ax.set_xlabel("Diarization error rate (%)")
    ax.set_xlim(-1, 100)
    ax.set_xticks(np.arange(0, 101, 20))
    for i, s in enumerate(reversed(keys)):
        a, b = original[s], modified[s]
        assert 0 <= min(a, b) <= max(a, b) < 100
        ax.plot([a, b], [i, i], color=C[2], lw=1)
        ax.plot(a, i, "o", ms=5, color=C[2])
        ax.plot(b, i, "s", ms=4.8, mfc="white", color=C[2], mew=1)
    handles = [
        Line2D([], [], ls="", color=C[2], marker=m, mfc=fc, ms=5, label=l)
        for m, fc, l in [
            ("o", C[2], "Native slots"),
            ("s", "white", "Windowed ID tracking"),
        ]
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        bbox_transform=fig.transFigure,
        ncol=2,
    )
    export(fig, "context", "03_context_der")


def cases():
    # These are consecutive ASR word groups, not a uniformly sampled timeline.
    # Group only adjacent words with identical IDs in all four transcriptions.
    spec = [
        (
            "OV20_session0",
            "(a)  LibriCSS   /   Three speakers",
            [
                (5.53, 5.69, "7127", 43),
                (5.93, 5.93, "7127", 44),
                (6.65, 7.21, "1089", 56),
                (8.89, 9.37, "121", 53),
            ],
        ),
        (
            "01_00015_dis",
            "(b)  MTSD dis   /   Context reset at 245.52 s",
            [
                (244.49, 245.13, "26", 47),
                (245.93, 245.93, "26", 30),
                (246.09, 246.09, "26", 28),
                (246.41, 246.41, "26", 49),
                (250.89, 250.89, "2843", 29),
                (251.05, 251.13, "2843", 30),
            ],
        ),
    ]
    identifiers = ["reference", *SERIES, "native_context"]
    labels = ["Reference", "Spatial", "Acoustic", "Context", "Native slots"]
    palette = ["#202020", *C, C[2]]
    fig = plt.figure(figsize=(7.05, 2.08))
    ax = fig.add_axes([0.134, 0.04, 0.86, 0.818])
    ax.set_xlim(0, 409)
    ax.set_ylim(-0.5, 6.66)
    ax.set_yticks(range(5), labels[::-1])
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.text(-5, 5, "Emission (s)", ha="right", va="center")
    ax.text(-5, 6, "ASR text", ha="right", va="center")
    ax.axhline(4.5, color="black", lw=0.8)
    ax.axhline(3.5, color="black", lw=0.55)
    start = 0
    selected = []
    for s, title, specs in spec:
        file = RUN / s / "native/words.csv"
        if not file.exists() and PARTIAL:
            return plt.close(fig)
        words = read(file)
        n = len(selected)
        blocks = []
        rttm = next((FIG.parent / "data").glob(f"*/{s}.rttm"))
        truth = [l.split() for l in rttm.read_text().splitlines()]
        if s.startswith("01_"):
            meta = json.loads((RUN / s / "run.json").read_text())
            assert (
                1023 in meta["context_reset_after_chunks"]
                and round(1023 * 0.24, 2) == 245.52
            )
        lo = start
        for a, b, speaker, width in specs:
            group = [q for q in words if a <= float(q["emit_grid_s"]) <= b]
            assert group and all(
                len({q[k] for q in group}) == 1 for k in identifiers[1:]
            )
            for q in group:
                # LibriCSS speaker IDs also matched by source transcript.
                if s.startswith("01_"):
                    t = float(q["emit_grid_s"]) - 0.4
                    match = [
                        l[7]
                        for l in truth
                        if float(l[3]) <= t < float(l[3]) + float(l[4])
                    ]
                    assert match == ["libri_" + speaker]
                selected.append(dict(session=s, reference=speaker, **q))
            text = " ".join(q["word"] for q in group)
            text = (
                text.replace("wait no", "wait\nno")
                .replace("sounded strange", "sounded\nstrange")
                .replace("danger as", "danger\nas")
            )
            ax.text(
                start + width / 2,
                6,
                text,
                ha="center",
                va="center",
                fontsize=8.3,
                linespacing=1.02,
            )
            ax.text(
                start + width / 2, 5, f"{a:.2f}", ha="center", va="center", fontsize=8.4
            )
            blocks.append((start, width, dict(group[0], reference=speaker)))
            start += width
        assert len(selected) - n == sum(
            specs[0][0] <= float(q["emit_grid_s"]) <= specs[-1][1] for q in words
        )
        ax.text(
            (lo + start) / 2,
            7.03,
            title,
            ha="center",
            va="center",
            weight="bold",
            fontsize=9,
        )
        for j, key in enumerate(identifiers):
            y = 4 - j
            left = lo
            for idx, (x0, width, q) in enumerate(blocks):
                if idx + 1 < len(blocks) and blocks[idx + 1][2][key] == q[key]:
                    continue
                right = x0 + width
                color = palette[j]
                if q[key] == "UNK":
                    ax.text(
                        (left + right) / 2,
                        y,
                        "UNK",
                        ha="center",
                        va="center",
                        weight="bold",
                        color=CHANCE,
                        fontsize=8,
                    )
                else:
                    ax.add_patch(
                        Rectangle(
                            (left + 1.4, y - 0.37),
                            right - left - 2.8,
                            0.74,
                            facecolor=mpl.colors.to_rgba(color, 0.105),
                            lw=0,
                        )
                    )
                    ax.plot(
                        [left + 1.4, right - 1.4],
                        [y - 0.35] * 2,
                        color=color,
                        lw=0.8,
                        solid_capstyle="butt",
                    )
                    ax.text(
                        (left + right) / 2,
                        y + 0.02,
                        q[key],
                        ha="center",
                        va="center",
                        fontsize=8.5,
                    )
                left = right
        if start < 409:
            ax.axvline(start, color="black", lw=0.8)
    assert start == 409
    if not PARTIAL:
        with (DATA / "case_words.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=selected[0])
            w.writeheader()
            w.writerows(selected)
    export(fig, "modal_comparison", "04_case_study")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=int, choices=[0, 1])
    args = ap.parse_args()
    PARTIAL = args.preview is not None
    OUT = Path("/tmp") / f"array8_palette{args.preview}" if PARTIAL else FIG
    C = PALETTES[args.preview or 0]
    probe()
    distance()
    cache()
    cases()
