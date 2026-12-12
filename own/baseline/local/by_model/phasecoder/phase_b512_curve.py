"""Plot native training and validation CE from optimizer and development receipts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def run(roots, output, font, end):
    font_manager.fontManager.addfont(font)
    if font_manager.FontProperties(fname=font).get_name() != "Times New Roman":
        raise ValueError("Expected Times New Roman")
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
        }
    )
    rows = []
    for root in roots:
        for path in root.glob("step-*.json"):
            d = json.loads(path.read_text())
            step = d["step"]
            if step > end:
                continue
            panels = d["panels"]
            val = [v for k, v in panels.items() if k.endswith("ch_clean")]
            n = sum(v["active"] + v["negative"] for v in val)
            valid = (
                sum((v["active"] + v["negative"]) * v["total_loss"] for v in val) / n
                if n
                else None
            )
            rows.append((step, d["loss"], valid))
    rows.sort()
    assert len({r[0] for r in rows}) == len(rows)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.with_suffix(".csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("update", "training_loss", "held_room_total_loss"))
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(3.48, 2.05), layout="constrained")
    ax.plot(
        [s / 1000 for s, _, _ in rows],
        [l for _, l, _ in rows],
        color="#126D8A",
        lw=0.95,
        label="Training",
    )
    val = [(s / 1000, v) for s, _, v in rows if v is not None]
    ax.plot(*zip(*val), color="#AE4B1F", lw=0.95, label="Unseen rooms")
    if end > 10000:
        ax.axvline(10, color="black", ls=":", lw=0.8, label="Sampler change")
    if end > 50000:
        ax.axvline(50, color="black", ls="--", lw=0.8, label="Nyquist phase change")
    ax.set(
        xlabel="Optimizer updates (thousands)",
        ylabel="Weighted cross-entropy",
        xlim=(0, end / 1000),
        ylim=(0, None),
    )
    ax.set_xlabel(ax.get_xlabel(), labelpad=2)
    ax.set_ylabel(ax.get_ylabel(), labelpad=2)
    ax.tick_params(direction="out", length=3, pad=2)
    ax.legend(frameon=False, fontsize=7, handlelength=1.6, labelspacing=0.2)
    fig.savefig(
        output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--font", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--until", type=int, required=True)
    a = p.parse_args()
    run(a.roots, a.output, a.font, a.until)
