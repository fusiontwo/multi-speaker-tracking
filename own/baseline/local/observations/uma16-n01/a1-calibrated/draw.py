"""Draw the two A1 figures from the measurement tables."""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from paper_figures import DEFAULT_FONT, setup, title

YELLOW, BLUE = "#FCDA58", "#2781C5"


def save(fig, folder, name):
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=600)
    plt.close(fig)


def calibration():
    data = np.genfromtxt(OUT / "sweep_similarity.csv", delimiter=",", names=True)
    frequency = np.unique(data["frequency_hz"])
    similarity = data["squared_similarity"].reshape(len(frequency), 9, 9)
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.22))
    fig.subplots_adjust(left=.13, right=.979, bottom=.32, top=.88, wspace=.25)
    cmap = LinearSegmentedColormap.from_list("palette_blue", ["white", "#D4E6F3", BLUE])
    for ax, (lo, hi), label in zip(axs, [(300, 1000), (2000, 3200)], ["(a)  0.3–1 kHz", "(b)  2–3.2 kHz"]):
        take = (frequency >= lo) & (frequency < hi if hi == 1000 else frequency <= hi)
        matrix = similarity[take].mean(axis=0)
        im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                       extent=(.5, 9.5, 9.5, .5))
        ax.set(xticks=[1,3,5,7,9], yticks=[1,3,5,7,9], xlabel="Seat at end test")
        ax.tick_params(labelsize=7)
        title(ax, label)
    axs[0].set_ylabel("Seat at start test")
    bar = fig.colorbar(im, cax=fig.add_axes([.25,.123,.59,.038]), orientation="horizontal", ticks=[0,.5,1])
    bar.ax.tick_params(labelsize=7, pad=1)
    bar.set_label("Spatial similarity", labelpad=0)
    save(fig, OUT, "a1-seat-signatures")


def retrieval(separate=False):
    d = np.genfromtxt(OUT / "pair_windows.csv", delimiter=",", names=True)
    target = np.stack([d["seat_a"], d["seat_b"]], axis=1)
    ranked = np.sort(np.stack([d["ranked_first"], d["ranked_second"]], axis=1), axis=1)
    joint = np.stack([d["joint_a"], d["joint_b"]], axis=1)
    adjacent = np.diff(target, axis=1).ravel() == 1  # S10 is empty, so S01 and S09 are two slots apart.
    near = [np.ones(len(d), bool), adjacent, ~adjacent]
    bins = [0, 3, 6, 12, 24, np.inf]
    gap = [(d["level_gap_db"] >= lo) & (d["level_gap_db"] < hi) for lo, hi in zip(bins, bins[1:])]
    if separate:
        fig_a, a = plt.subplots(figsize=(3.45, 2.43))
        fig_b, b = plt.subplots(figsize=(3.45, 2.43))
        for panel in (fig_a, fig_b):
            panel.subplots_adjust(left=.145, right=.98, top=.87, bottom=.18)
    else:
        fig, (a,b) = plt.subplots(1,2,figsize=(7.10,2.65),gridspec_kw={"width_ratios":[1,1.14]})
        fig.subplots_adjust(left=.076,right=.985,top=.87,bottom=.28,wspace=.32)
    for ax in (a,b):
        ax.set(ylim=(0,104), yticks=[0,25,50,75,100])
        ax.grid(axis="y", color="#9A9A9A", alpha=.35, linewidth=.45)
        ax.set_axisbelow(True)
    for k,(pred, color, marker, style, label) in enumerate([
            (ranked, YELLOW, "o", "--", "Rank seats individually"),
            (joint, BLUE, "s", "-", "Fit two seats jointly")]):
        hit = (pred == target).all(axis=1)
        pct = [100*hit[m].mean() for m in near]
        loc = np.arange(3) + (k-.5)*.32
        a.bar(loc, pct, width=.28, color=color, edgecolor="black", lw=.8, label=label)
        for x,y in zip(loc,pct):
            a.text(x,y+2,f"{y:.1f}",ha="center",va="bottom",fontsize=7.7)
        b.plot(range(5),[100*hit[m].mean() for m in gap],ls=style,marker=marker,
               color=color,lw=1.6,mec="black",mew=.8,ms=4.7,label=label)
    a.set(xticks=range(3), xticklabels=["All pairs","Adjacent","Nonadjacent"],xlim=(-.48,2.48),
          ylabel="Both seats correct (%)",xlabel="Annotated seat pair")
    b.set(xticks=range(5),xticklabels=["0–3","3–6","6–12","12–24","≥24"],xlim=(-.25,4.25),
          xlabel="Playback level difference (dB)",ylabel="Both seats correct (%)")
    title(a,"(a)  Seat spacing reverses the ranking")
    title(b,"(b)  Pair recovery falls as the level gap grows")
    if separate:
        for ax, suffix in [(a, "a-seat-spacing"), (b, "b-level-gap")]:
            legend = ax.legend(loc="upper right", frameon=True, fancybox=False,
                               facecolor="white", edgecolor="black", framealpha=1,
                               handlelength=1.15, handletextpad=.45, borderpad=.32, labelspacing=.25)
            legend.get_frame().set_linewidth(.8)
            save(ax.figure, OUT, f"a1-overlap-retrieval-{suffix}")
        return
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.53,.003),
               ncol=2, handlelength=2, columnspacing=1.8)
    save(fig, OUT, "a1-overlap-retrieval")


if __name__ == "__main__":
    setup(DEFAULT_FONT)
    calibration()
    retrieval()
    retrieval(separate=True)
