"""Render single-question research figures from measured paired run records."""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

COLORS = ["#005A87", "#B35A24", "#256B60", "#68627D"]


def figure():
    fig, ax = plt.subplots(figsize=(4.3, 2.8), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y", alpha=0.17)
    ax.set_axisbelow(True)
    return fig, ax


def errors(ax, x, values, color, label=None):
    means = np.array([v["estimate"] for v in values])
    limits = np.array([v["ci95"] for v in values]).T
    ax.errorbar(
        x,
        means,
        yerr=[means - limits[0], limits[1] - means],
        fmt="o-",
        ms=4,
        lw=1.3,
        capsize=3,
        color=color,
        label=label,
    )


def save(fig, out, name):
    for ext in ["pdf", "png"]:
        fig.savefig(out / (name + "." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def percent(v):
    return dict(estimate=100 * v["estimate"], ci95=[100 * n for n in v["ci95"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("cue", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--heldout", type=Path, required=True, help="Paired held-out MOSS log scores"
    )
    p.add_argument(
        "--microphones",
        type=Path,
        required=True,
        help="Official test microphone-intervention scores",
    )
    p.add_argument(
        "--onsets",
        required=True,
        type=Path,
        help="Measured first-appearance deadlines in the CPU live stream",
    )
    a = p.parse_args()
    s = json.loads(a.scores.read_text())
    cues = json.loads(a.cue.read_text())
    a.out.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )
    fig, ax = figure()
    for i, (name, display) in enumerate(
        [
            ("community1", "Community-1"),
            ("diarizen", "DiariZen"),
            ("nemotron_offline", "Nemotron (offline)"),
        ]
    ):
        vals = [percent(s[name]["summary"][str(j) + "_errors"]) for j in (1, 2, 3)]
        errors(ax, np.arange(3) + (i - 1) * 0.045, vals, COLORS[i], display)
    ax.set(
        xticks=range(3),
        xticklabels=["1", "2", "3 or more"],
        ylabel="Diarization error rate (%)",
        xlabel="Simultaneously active reference speakers",
        ylim=(0, None),
    )
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, a.out, "overlap")
    contrasts = json.loads(a.microphones.read_text())["contrasts"]
    fig, ax = figure()
    for i, key in enumerate(
        ["seven_minus_copy7", "seven_minus_steered", "seven_minus_rockfall"]
    ):
        errors(ax, [i], [percent(contrasts[key])], COLORS[i])
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.set(
        xticks=range(3),
        xlim=(-0.4, 2.4),
        xticklabels=[
            "Same mic\n× 7 copies",
            "GCC-aligned\narray mean",
            "Other device,\none mic",
        ],
        ylabel="DER difference (percentage points)",
        xlabel="Comparator for seven-microphone voting",
    )
    save(fig, a.out, "microphones")
    fig, ax = figure()
    rows = np.array(
        [[r["si_sdri_db"][str(k)] for k in (-15, 0, 15)] for r in cues["rows"]]
    )
    rng = np.random.default_rng(20261123)
    sample = rows[rng.integers(len(rows), size=(5000, len(rows)))].mean(axis=1)
    vals = [
        dict(estimate=m, ci95=ci)
        for m, ci in zip(rows.mean(0), np.quantile(sample, [0.025, 0.975], axis=0).T)
    ]
    errors(ax, [-15, 0, 15], vals, COLORS[0])
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.set(
        xticks=[-15, 0, 15],
        xlabel="Target azimuth offset (degrees)",
        ylabel="Reference-channel SI-SDR gain (dB)",
    )
    save(fig, a.out, "direction")
    times = json.loads(a.onsets.read_text())["first_appearance_deadlines"]
    fig, ax = figure()
    for i, (key, label) in enumerate(
        [
            ("first", "First appearance before 30 s"),
            ("late_first", "First appearance at or after 30 s"),
        ]
    ):
        curve = times[key]
        x = np.array([r["seconds"] for r in curve])
        y = 100 * np.array([r["estimate"] for r in curve])
        lo, hi = 100 * np.array([r["ci95"] for r in curve]).T
        ax.fill_between(x, lo, hi, color=COLORS[i], alpha=0.16, linewidth=0)
        ax.plot(
            x,
            y,
            color=COLORS[i],
            linestyle="-" if i == 0 else "--",
            linewidth=1.7,
            label=label,
        )
    ax.set(
        xlim=(0.5, 2.5),
        ylim=(0, 100),
        xticks=[0.5, 1, 1.5, 2, 2.5],
        xlabel="Deadline after first speech onset (s)",
        ylabel="Correct speaker slot available (%)",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, a.out, "onset_deadline")
    scores = json.loads(a.heldout.read_text())["gains_bits_per_token"]["lexical"]
    fig, ax = figure()
    for i, key in enumerate(
        ["context_given_array", "unrelated_given_array", "source_given_array"]
    ):
        errors(ax, [i], [scores[key]["session"]], COLORS[i])
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.set(
        xticks=range(3),
        xlim=(-0.45, 2.45),
        xticklabels=["Same vs.\nempty", "Other vs.\nempty", "Same vs.\nother"],
        ylabel="Lexical log-loss reduction\n(bits per reference token)",
        xlabel="Source of preceding text (32 tokens)",
    )
    save(fig, a.out, "context_evidence")


if __name__ == "__main__":
    main()
