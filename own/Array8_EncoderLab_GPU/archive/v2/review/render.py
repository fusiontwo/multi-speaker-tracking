"""Print assets from the audit CSVs. Run in the existing invention-docs environment."""

import csv
import os
import json
from pathlib import Path
import numpy as np
import pymupdf as pdf
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties, findfont
from matplotlib.patches import Rectangle, FancyArrowPatch
from .blocks import blocks

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "figures"
D = ROOT / "logs/review_v2/analysis"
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
        "svg.hashsalt": "array8v2",
        "legend.frameon": False,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    }
)
S = ["spatial", "acoustic", "context", "native_context"]
LABEL = ["Spatial", "Acoustic", "Context", "Native"]
C = ["#175E98", "#BD580E", "#0B7964", "#593982"]
RED = "#AA2026"
if os.getenv("ALT_PALETTE"):
    C = ["#3D519F", "#A34671", "#147D88", "#70401D"]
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
    out = F / folder / "v2"
    out.mkdir(exist_ok=True, parents=True)
    if os.getenv("ALT_PALETTE"):
        out = Path("/tmp")
    p = out / name
    fig.savefig(p.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(p.with_suffix(".svg"))
    plt.close(fig)
    doc = pdf.open(p.with_suffix(".pdf"))
    page = doc[0]
    fonts = page.get_fonts()
    assert fonts and all("TimesNewRoman" in t[3] and t[0] for t in fonts), fonts
    svg = p.with_suffix(".svg").read_text()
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


def charts():
    q = [
        r
        for r in read("embedding")
        if r["scope"] == "all" and r["subset"] == "base" and float(r["gap_s"]) == 2.4
    ]
    keys = list(dict.fromkeys(r["session"] for r in q))
    fig = plt.figure(figsize=(3.49, 2.53))
    ax = fig.add_axes([0.31, 0.181, 0.677, 0.719])
    ax.axvline(0.5, color=RED, ls="--", lw=0.8)
    marks = ["o", "s", "^"]
    for i, s in enumerate(keys):
        for j, r in enumerate([r for r in q if r["session"] == s]):
            y = 5 - i + 0.235 * (1 - j)
            ax.plot([float(r["p10"]), float(r["p90"])], [y, y], color=C[j], lw=1.15)
            ax.plot(
                float(r["mean_auc"]),
                y,
                marks[j],
                ms=4.1,
                color=C[j],
                label=LABEL[j] if not i else None,
            )
    n = [r["dyads"] for r in q if r["branch"] == "spatial"]
    ax.set(
        ylim=(-0.6, 5.6),
        xlim=(0.34, 1.025),
        xticks=np.arange(0.4, 1.01, 0.1),
        yticks=range(5, -1, -1),
        xlabel="Same-speaker ROC AUC",
    )
    ax.set_yticklabels(
        [
            f"{a} ({b})"
            for a, b in zip(
                ["MTSD dis", "MTSD pre", "AMI", "NOTSOFAR", "LibriCSS", "LOCATA"], n
            )
        ]
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.39, 0.994),
        ncol=3,
        handlelength=1,
        handletextpad=0.25,
        columnspacing=0.8,
        borderpad=0.2,
    )
    export(fig, "modal_comparison", "01_embedding_auc")
    if os.getenv("ALT_PALETTE"):
        return
    with (ROOT / "logs/phase_only/analysis/delay_vs_auc.csv").open(
        encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))
    pairs = {
        (q["session"], *sorted([q["speaker_a"], q["speaker_b"]])): float(q["auc"])
        for q in read("dyads")
        if q["scope"] == "all" and q["branch"] == "spatial" and float(q["gap_s"]) == 2.4
    }
    fig = plt.figure(figsize=(3.49, 2.24))
    ax = fig.add_axes([0.174, 0.215, 0.809, 0.65])
    ax.axhline(0.5, color=RED, ls="--")
    for i, s in enumerate(keys[:2]):
        xs = [q for q in rows if q["session"] == s]
        host = json.loads((ROOT / "data/mtsd" / (s + "_info.json")).read_text())[
            "host_label"
        ]
        assert len(xs) == 55 and all(
            host not in [q["speaker_a"], q["speaker_b"]] for q in xs
        )
        ax.plot(
            [float(q["gap_samples"]) for q in xs],
            [pairs[s, *sorted([q["speaker_a"], q["speaker_b"]])] for q in xs],
            ["o", "^"][i],
            ms=3.6,
            color=C[0],
            mfc=["white", C[0]][i],
            mew=0.8,
            label=["dis (55)", "pre (55)"][i],
        )
    ax.set(
        xlabel="Absolute delay difference (samples at 16 kHz)",
        ylabel="Spatial ROC AUC",
        ylim=(0.38, 1.03),
    )
    ax.legend(
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(-0.05, 1),
        handlelength=0.9,
        columnspacing=1,
        handletextpad=0.2,
        borderpad=0.12,
    )
    ax.text(
        0.993,
        1.09,
        "Hosts excluded",
        ha="right",
        va="center",
        transform=ax.transAxes,
        fontsize=8,
    )
    export(fig, "spatial", "02_delay")
    # Speech-only exact set correctness, common global assignment.
    rows = read("complement")
    pooled = []
    for subset in ["base", "extension"]:
        for cond in [
            "single",
            "overlap",
            "silence",
            "short",
            "long",
            "switch",
            "return",
        ]:
            for a, b in [(S[i], S[j]) for i in range(3) for j in range(i + 1, 4)]:
                sub = [
                    r
                    for r in rows
                    if r["subset"] == subset
                    and r["condition"] == cond
                    and r["A"] == a
                    and r["B"] == b
                    and r["role"] != "development"
                ]
                if not sub:
                    continue
                v = np.sum(
                    [
                        [
                            float(r[key + "_s"])
                            for key in (
                                "both_correct",
                                "A_only",
                                "B_only",
                                "both_wrong",
                            )
                        ]
                        for r in sub
                    ],
                    0,
                )
                if not v.sum():
                    continue
                pooled.append(
                    [
                        subset,
                        cond,
                        a,
                        b,
                        len(sub),
                        v.sum(),
                        *v,
                        *list(100 * v / v.sum()),
                        100 * v[2] / (v[2] + v[3]) if v[2] + v[3] else "",
                        100 * v[1] / (v[1] + v[3]) if v[1] + v[3] else "",
                    ]
                )
    write(
        D / "pooled.csv",
        [
            [
                "subset",
                "condition",
                "A",
                "B",
                "recordings",
                "seconds",
                "both_correct_s",
                "A_only_s",
                "B_only_s",
                "both_wrong_s",
                "both_pct",
                "A_only_pct",
                "B_only_pct",
                "neither_pct",
                "B_given_A_wrong",
                "A_given_B_wrong",
            ],
            *pooled,
        ],
    )
    fig = plt.figure(figsize=(7.05, 2.85))
    colors = ["#E5ECEB", "#275982", "#AF530C", "#45434D"]
    for i, subset in enumerate(["base", "extension"]):
        for j, cond in enumerate(["single", "overlap"]):
            sub = [q for q in pooled if q[:2] == [subset, cond]]
            if not sub:
                continue
            ax = fig.add_axes([0.157 + j * 0.432, 0.535 - i * 0.39, 0.395, 0.296])
            for y, row in enumerate(sub):
                left = 0
                for k, v in enumerate(row[10:14]):
                    ax.barh(
                        5 - y,
                        v,
                        left=left,
                        height=0.77,
                        color=colors[k],
                        edgecolor="white",
                        lw=0.35,
                        hatch="///" if k == 2 else None,
                    )
                    if v >= 10:
                        ax.text(
                            left + v / 2,
                            5 - y,
                            f"{v:.0f}",
                            ha="center",
                            va="center",
                            color="white" if k else "black",
                            fontsize=7.5,
                            bbox=dict(facecolor=colors[k], edgecolor="none", pad=0.15),
                        )
                    left += v
            ax.set(
                xlim=(0, 100),
                ylim=(-0.55, 5.55),
                yticks=range(5, -1, -1),
                xticks=[0, 25, 50, 75, 100],
            )
            ax.set_yticklabels(
                [f"{LABEL[S.index(q[2])]} / {LABEL[S.index(q[3])]}" for q in sub]
                if not j
                else []
            )
            ax.tick_params(
                axis="both", length=2, pad=2, labelsize=8, labelbottom=bool(i)
            )
            ax.set_title(
                f"({chr(97 + i * 2 + j)})  {['Base, excl. dev', 'Extension'][i]} · {cond} · {sub[0][5]:,.0f} s",
                fontsize=8.5,
                pad=2,
            )
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=c, ec="white", hatch="///" if i == 2 else "")
        for i, c in enumerate(colors)
    ]
    fig.legend(
        handles,
        ["Both correct", "First only", "Second only", "Both wrong"],
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.55, 1.018),
        handlelength=1.5,
        handletextpad=0.35,
    )
    fig.text(
        0.575,
        0.012,
        "Share of frames with exact speaker-set decisions (%)",
        ha="center",
    )
    export(fig, "modal_comparison", "05_complementarity")


def number(x):
    return f"{float(x):.2f}" if x else "N/A"


def table_data():
    recordings = read("recordings")
    scores = read("scores")
    system = [
        "Spatial",
        "Acoustic",
        "Context (windowed tracker)",
        "Context (native 8 slots)",
    ]
    for sub in ["base", "extension"]:
        rs = [q for q in recordings if q["subset"] == sub]
        if not rs:
            continue
        a, b = [], []
        for q in rs:
            m, t = divmod(float(q["end_s"]), 60)
            role = dict(
                development="Dev.",
                motion="Motion",
                evaluation="Eval.",
                unscored="Output",
            )[q["role"]]
            a.append(
                [
                    q["corpus"],
                    q["session"],
                    q["mode"],
                    q["array"] + " (" + q["channels"] + ")",
                    q["ref_ids"] or "N/A",
                    f"{int(m):02}:{t:05.2f}",
                    number(q["overlap_pct"]),
                    q["annotation"],
                    role,
                ]
            )
            for r in [x for x in scores if x["session"] == q["session"]]:
                b.append(
                    [
                        q["session"],
                        system[S.index(r["system"])],
                        (r["ref_ids"] or "N/A") + " → " + r["pred_ids"],
                        *[
                            number(r[k])
                            for k in (
                                "der",
                                "miss",
                                "fa",
                                "confusion",
                                "jer",
                                "single_der",
                                "overlap_der",
                            )
                        ],
                    ]
                )
        yield (
            "01_datasets",
            sub,
            [
                "Corpus",
                "Recording",
                "Acquisition",
                "Array (ch.)",
                "Ref.\nIDs",
                "Scored\nmm:ss.ss",
                "Overlap\n(%)",
                "Reference",
                "Use",
            ],
            a,
        )
        yield (
            "02_online_der",
            sub,
            [
                "Recording",
                "System",
                "Ref → Pred\nIDs",
                "DER ↓",
                "Miss ↓",
                "FA ↓",
                "Confusion ↓",
                "JER ↓",
                "Single-speaker\nDER ↓",
                "Overlap\nDER ↓",
            ],
            b,
        )


def tables():
    dest = F / "tables/v2"
    dest.mkdir(exist_ok=True, parents=True)
    for name, subset, header, data in table_data():
        der = name[1] == "2"
        key = name + "_" + subset
        write(dest / (key + ".csv"), [[k.replace("\n", " ") for k in header], *data])
        caption = (
            "Online diarization performance by recording and system (errors in percent)."
            if der
            else "Dataset and recording characteristics. Overlap is relative to speech time."
        )
        if subset == "extension":
            caption = "Additional recordings. " + caption

        def esc(x):
            return (
                x.replace("_", r"\_")
                .replace("%", r"\%")
                .replace("↓", r"$\downarrow$")
                .replace("→", r"$\rightarrow$")
                .replace("\n", " ")
            )

        tex = [
            r"% Requires booktabs, multirow and graphicx.",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{" + caption + "}",
            r"\label{tab:" + key.replace("_", "-") + "}",
            r"\setlength{\tabcolsep}{3pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}ll" + "r" * (len(header) - 2) + r"@{}}",
            r"\toprule",
            " & ".join(map(esc, header)) + r" \\",
            r"\midrule",
        ]
        for i, row in enumerate(data):
            q = list(map(esc, row))
            if der:
                q[0] = r"\multirow{4}{*}{" + q[0] + "}" if not i % 4 else ""
                if i and not i % 4:
                    tex.append(r"\midrule")
            tex.append(" & ".join(q) + r" \\")
        tex.extend([r"\bottomrule", r"\end{tabular}}"])
        if subset == "base":
            tex.append(
                r"\par\small WOLF has no verified timed reference. Its duration is processed time."
            )
        tex.append(r"\end{table*}")
        (dest / (key + ".tex")).write_text("\n".join(tex) + "\n")
        widths = np.array(
            [71, 105, 47, 31, 31, 30, 49, 30, 58, 43]
            if der
            else [62, 75, 58, 60, 25, 44, 37, 71, 36]
        )
        widths = widths * (W - 5) / widths.sum()
        x = np.r_[2.5, 2.5 + np.cumsum(widths)]
        nmax = 28 if der else 12
        for j in range(0, len(data), nmax):
            group = data[j : j + nmax]
            step = 12.6 if der else 15
            h = 28 + step * len(group)
            ax = canvas(h + 15)
            for k, label in enumerate(header):
                txt(ax, (x[k] + x[k + 1]) / 2, 14, label, 7.9, True)
            for y in [2, 26, h]:
                line(ax, x[0], y, x[-1], y)
            for i, row in enumerate(group):
                y = 27 + step * (i + 0.5)
                if der and i and i % 4 == 0:
                    line(
                        ax, x[0], y - step / 2, x[-1], y - step / 2, "#808080", lw=0.55
                    )
                for k, label in enumerate(row):
                    if der and k == 0 and i % 4:
                        continue
                    left = k < 2
                    pos = x[k] + 1.5 if left else (x[k] + x[k + 1]) / 2
                    txt(
                        ax,
                        pos,
                        y + (step * 1.5 if der and k == 0 else 0),
                        label,
                        7.8 if der else 8,
                        der and k == 3,
                        "left" if left else "center",
                        C[i % 4] if der and k == 1 else "black",
                    )
            footer = (
                "Errors in %. IDs count active speakers."
                if der
                else "Overlap uses speech time. Durations exclude incomplete 240 ms chunks."
            )
            if subset == "base":
                footer += (
                    "  WOLF has no timed reference. Its duration is processed time."
                )
            txt(ax, 3, h + 7.4, footer, 7.8, False, "left")
            export(
                ax.figure,
                "tables",
                key + (f"_{1 + j // nmax}" if len(data) > nmax else ""),
            )


def cases():
    rows = read("cases")
    labels = ["Reference", "Spatial", "Acoustic", "Context tracker", "Native slots"]
    titles = [
        "LibriCSS     Three speakers in one short exchange",
        "MTSD dis     Two speakers at similar measured delays",
        "LibriCSS     Spatial and Acoustic detect the change",
        "LibriCSS     All four systems miss the change at “He”",
    ]
    for page, order in enumerate(("ab", "cd")):
        ax = canvas(476)
        for idx, tag in enumerate(order):
            raw = [q for q in rows if q["case"] == tag]
            if not raw:
                continue
            items = [q for q in raw if q["word"]]
            y0 = idx * 229
            left, right = 75, W - 3
            txt(ax, 3, y0 + 7, f"({tag})   " + titles[ord(tag) - 97], 9.5, True, "left")
            txt(
                ax,
                right,
                y0 + 7,
                "ASR indices " + items[0]["asr_index"] + "–" + items[-1]["asr_index"],
                8,
                False,
                "right",
            )
            # A separate proportional time strip. Excerpts alone use word alignment.
            turns = list(
                dict.fromkeys(
                    (q["reference"], float(q["ref_start"]), float(q["ref_end"]))
                    for q in raw
                )
            )
            lo, hi = min(t[1] for t in turns), max(t[2] for t in turns)

            def tx(sec):
                return left + (right - left) * (sec - lo) / (hi - lo)

            txt(ax, left - 6, y0 + 30, "Reference (s)", 8, False, "right")
            for j, (who, a, b) in enumerate(turns):
                y = y0 + 18 + j * 11
                rect(ax, tx(a), y, tx(b) - tx(a), 10, "#555555", "#F4F4F4")
                label = f"{who}   {a:.2f}–{b:.2f}"
                if tx(b) - tx(a) < len(label) * 3.8:
                    txt(ax, tx(b) + 3, y + 5, label, 7.6, False, "left")
                else:
                    txt(ax, (tx(a) + tx(b)) / 2, y + 5, label, 7.6)
            if tag == "b":
                x = tx(245.52)
                line(ax, x, y0 + 15, x, y0 + 42, RED, "--")
                txt(ax, x - 4, y0 + 33, "Reset 245.52 s", 8, True, "right", RED)
            widths = np.array([max(len(q["word"]) * 4.4 + 7, 29) for q in items])
            bounds = left + np.r_[0, widths.cumsum()] * (right - left) / widths.sum()
            mid = (bounds[:-1] + bounds[1:]) / 2
            txt(ax, left - 6, y0 + 61, "Emission (s)", 8, False, "right")
            for x, q in zip(mid, items):
                txt(ax, x, y0 + 61, f"{float(q['emit_grid_s']):.2f}", 7.9)
            for j, k in enumerate(["reference", *S]):
                y = y0 + 69 + j * 27
                tint = ["#333333", *C][j]
                txt(ax, left - 6, y + 12.5, labels[j], 8.5, True, "right", tint)
                groups = list(blocks(items, k))
                assert " ".join(q[-1] for q in groups) == " ".join(
                    q["word"] for q in items
                )
                for a, b, id, _ in groups:
                    color = RED if id == "UNK" else tint
                    rect(
                        ax,
                        bounds[a] + 0.65,
                        y,
                        bounds[b] - bounds[a] - 1.3,
                        24,
                        color,
                        "#FFF5F5" if id == "UNK" else "white",
                    )
                    txt(
                        ax, (bounds[a] + bounds[b]) / 2, y + 6.1, id, 8.4, True, c=color
                    )
                    for i in range(a, b):
                        txt(ax, mid[i], y + 17.2, items[i]["word"], 8.6)
                if j:
                    for i in range(1, len(items)):
                        p, q = items[i - 1 : i + 1]
                        if "UNK" in (p[k], q[k]):
                            continue
                        change = q["reference"] != p["reference"]
                        if change != (p[k] != q[k]):
                            ax.plot(
                                bounds[i],
                                y + 1.6,
                                "v" if change else "o",
                                markerfacecolor=RED if change else "white",
                                markeredgecolor=RED,
                                ms=4.1,
                                mew=0.85,
                                zorder=10,
                            )
            note = {
                "a": "ASR deletion before “It sounded strange,”  /  "
                + " ".join(w["ref_word"] for w in raw if w["op"] == "delete"),
                "b": "Estimated reference IDs from RTTM at emission minus 400 ms. The words are ASR hypotheses.",
                "c": "The tracker keeps S5 across the boundary. Native slots keep S4.",
                "d": "Both Context paths switch on “had”, one word after “He”.",
            }[tag]
            txt(ax, left, y0 + 209, note, 8, False, "left")
            if idx == 0:
                line(ax, 3, 221, W - 3, 221, "#808080")
        line(ax, 3, 449, W - 3, 449)
        txt(
            ax,
            3,
            461,
            "Word-aligned blocks, not elapsed time. IDs are local to each row.",
            8.4,
            False,
            "left",
        )
        for x, mark, label in [(248, "v", "Missed change"), (327, "o", "False split")]:
            ax.plot(x, 461, mark, ms=4.5, mec=RED, mfc=RED if mark == "v" else "white")
            txt(ax, x + 5, 461, label, 8.4, False, "left")
        txt(ax, 389, 461, "UNK", 8.4, True, "left", RED)
        txt(ax, 412, 461, "Unassigned word", 8.4, False, "left")
        export(ax.figure, "modal_comparison", "04_case_" + order)


def architecture(index):
    color = C[index]
    head = [
        "Spatial    /    PhaseCoder",
        "Acoustic    /    Nemotron layer 15",
        "Context    /    Nemotron with speaker memory",
    ][index]
    ax = canvas(277)
    txt(ax, 3, 8, head, 10, True, "left", color)
    txt(
        ax,
        W - 3,
        8,
        "240 ms per update    ·    batch size 1 omitted",
        8.5,
        False,
        "right",
    )

    def arrow(a, b, y, control=False):
        ax.add_patch(
            FancyArrowPatch(
                (a, y),
                (b, y),
                arrowstyle="-|>",
                mutation_scale=8,
                shrinkA=0,
                shrinkB=0,
                lw=0.8,
                ls="--" if control else "-",
                color="black",
            )
        )

    def row(y, boxes, space=18, h=40, accent=-1, ctrl=(), dashed=()):
        w = (W - 6 - space * (len(boxes) - 1)) / len(boxes)
        for i, box in enumerate(boxes):
            x = 3 + i * (w + space)
            rect(
                ax,
                x,
                y,
                w,
                h,
                color if i == accent else "k",
                mpl.colors.to_rgba(color, 0.072) if i == accent else "white",
                "--" if i in dashed else "-",
            )
            if i:
                arrow(x - space, x, y + h / 2, i in ctrl)
            for j, line_ in enumerate(box):
                txt(
                    ax,
                    x + w / 2,
                    y + h / 2 + (j - (len(box) - 1) / 2) * 10.5,
                    line_,
                    8.25 if j else 8.65,
                    not j,
                    c=color if i == accent and not j else "black",
                )

    def header(y, label, note):
        txt(ax, 3, y, label, 8.7, True, "left", color)
        txt(ax, W - 3, y, note, 8, False, "right")

    if index == 0:
        row(
            20,
            [
                ("Array input", "C × (160 + 3,840)", "C = 7 or 8"),
                ("STFT 256 / 128", "C × 129 × 33", "Magnitude + phase"),
                ("Linear projection", "33C × 258", "33C × 256"),
                ("CLS + positions", "Mic, frame, order", "L × 256"),
                ("5 blocks + CLS", "L × 256", "CLS readout 1 × 256"),
            ],
            13,
            42,
            4,
        )
        header(
            74,
            "Inside each block",
            "L = 33C + 1   ·   232 or 265 tokens   ·   full attention",
        )
        row(
            84,
            [
                ("Q, K, V", "Each L × 4 × 256"),
                ("4 heads + output", "L × 1024 to L × 256"),
                ("Add, then LN", "L × 256"),
                ("FFN + ReLU", "256 to 256 to 256"),
                ("Add, then LN", "L × 256"),
            ],
            12,
            31,
            1,
        )
        header(
            127,
            "Speaker path",
            "Original mic order   ·   frame-major repeat is a separate control",
        )
        row(
            137,
            [
                ("CLS readout", "Dense + ReLU twice", "256 to 256 to 256"),
                ("PhaseCoder tap", "256 features", "No GCC-PHAT"),
                ("Unit-vector mean", "Up to 4 × 256", "One 256-vector"),
                ("Online prototypes", "Cosine threshold 0.85", "24 frames × 24 IDs"),
            ],
            19,
            39,
            1,
        )
        row(
            185,
            [
                ("Delay and sum", "C × 3,840 to B × 3,840"),
                ("Silero per beam", "B × (64 + 512) to 24 × B"),
                ("Max + hysteresis", "24 activity flags"),
                ("Gate ID output", "At most one ID per chunk"),
            ],
            19,
            30,
            2,
            (3,),
        )
        foot = "C = microphones. B = 11 linear, 12 circular or 10 WOLF beams. VAD controls activity and prototype updates."
    elif index == 1:
        row(
            20,
            [
                ("Reference mic", "353 + 3,840 samples", "Pre-emphasis"),
                ("STFT + power", "FFT 512, hop 160", "257 × 24"),
                ("Mel + log", "24 × 128", "Keep up to 6 chunks"),
                ("Stack 8 + project", "T × 1024 to T × 512", "Input LN"),
                ("31 blocks", "T × 512", "No carried cache"),
            ],
            13,
            42,
            4,
        )
        head_block(
            row, header, "T = 3 to 18 tokens   ·   bidirectional within available input"
        )
        header(
            127,
            "Layer 15 and the parallel activity head",
            "T = 3 for the isolated AUC probe",
        )
        row(
            137,
            [
                ("Block 15 tap", "T × 512"),
                ("Temporal mean", "Tracking uses all T"),
                ("Acoustic vector", "512 features"),
                ("Online prototypes", "Cosine threshold 0.976"),
            ],
            19,
            32,
            0,
        )
        row(
            178,
            [
                ("Block 31 + LN", "T × 512 to T × 192", "Conv to 1536 channels"),
                ("Subpixel ×8", "8T × 192", "ReLU, dense, ReLU"),
                ("Sigmoid on 8 slots", "8T × 8 to last 24 × 8", "Max over slots ≥ 0.5"),
                ("Gate ID output", "24 frames × 24 IDs", "One ID at most"),
            ],
            19,
            37,
            2,
            (3,),
        )
        foot = "T counts 80 ms tokens. The history control pools the latest 3 tokens. The online tracker pools up to 18."
    else:
        row(
            20,
            [
                ("Reference mic", "24 × 128 log-Mel", "Stack 8 frames"),
                ("Projection", "3 × 1024 to 3 × 512", "Current tokens"),
                ("Concat on time", "AOSC + FIFO + 3", "L × 512"),
                ("Input LN + tower", "31 blocks + final LN", "L × 512"),
                ("Current tap", "Last 3 × 512", "Mean for AUC"),
            ],
            13,
            42,
            2,
        )
        head_block(
            row,
            header,
            "L = cached + FIFO + 3 tokens   ·   no text input or future chunks",
        )
        header(
            127,
            "Activity head from all L tokens",
            "Slot scores are cropped after the classifier",
        )
        row(
            137,
            [
                ("Projection + conv", "L × 512 to L × 192", "Conv to 1536 channels"),
                ("Subpixel ×8", "8L × 192", "ReLU, dense, ReLU"),
                (
                    "Sigmoid on 8 slots",
                    "8L × 8 to last 24 × 8",
                    "Separate native output",
                ),
                ("Windowed tracker", "Slot-weighted 3 × 512", "24 frames × 24 IDs"),
            ],
            19,
            39,
            3,
        )
        row(
            185,
            [
                ("Cache update", "Tokens + slot logits"),
                ("AOSC / FIFO / move", "64 / 24 / 12 tokens"),
                ("Reset after chunk", "Quiet + age / slots, or 500"),
                ("Relink across windows", "Cosine threshold 0.72"),
            ],
            19,
            30,
            1,
            (2, 3),
            (2,),
        )
        foot = "Native uses 264 / 264 / 222, keeps eight slots and skips manual resets. Both paths attend across the available sequence."

    def down(x, y, to, control=False):
        ax.add_patch(
            FancyArrowPatch(
                (x, y),
                (x, to),
                arrowstyle="-|>",
                mutation_scale=7,
                shrinkA=0,
                shrinkB=0,
                lw=0.8,
                ls="--" if control else "-",
                color="black",
            )
        )

    if index < 2:
        down(449, 176 if index == 0 else 169, 185 if index == 0 else 178)
    else:
        down(449, 185, 176, True)
    txt(ax, 3, 224, foot, 8, False, "left")
    line(ax, 3, 233, W - 3, 233)
    row(
        241,
        [
            ("Shared ASR", "24 × 128 log-Mel"),
            ("FastConformer", "3 × 1024 per update"),
            ("RNN-T greedy", "First wordpiece step"),
            ("Speaker vote", "240 ms ending 400 ms earlier"),
        ],
        15,
        31,
    )
    export(ax.figure, "architecture", ["spatial", "acoustic", "context"][index])


def head_block(row, header, note):
    header(74, "Inside each block", note)
    row(
        84,
        [
            ("LN + Q, K, V", "8 heads × 64"),
            ("RoPE + attention", "Output width 512"),
            ("Residual add", "Width 512"),
            ("LN + GELU FFN", "512 to 2048 to 512"),
            ("Residual add", "Width 512"),
        ],
        12,
        31,
        1,
    )


if __name__ == "__main__":
    charts()
    if not os.getenv("ALT_PALETTE"):
        tables()
        cases()
        for i in range(3):
            architecture(i)
