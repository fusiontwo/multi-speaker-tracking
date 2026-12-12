"""Illustrate the paired localization diagnostic and aggregate its measured A1 outcomes."""
import argparse
import csv
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from scipy.signal import correlate
import soundfile as sf
from matplotlib.transforms import Bbox
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle

from draw import BLUE, DEFAULT_FONT, OUT, YELLOW, panel_legend, save, setup
from measure import BACK, DEFAULT_NIGHT, read_json
from analyze import END_GAP, reference

sys.path.insert(0, str(DEFAULT_NIGHT.parents[1]))
from recover16.qc import FS, POS, REF

CORAL, PALE_CORAL = "#F9716E", "#FDE3E2"
RED, GRID = "#B83F3D", "#9A9A9A"
WIDTH, HEIGHT = 7.10, 5.90
SCENE_PLOT_TOP, SCENE_PLOT_HEIGHT = .67, .76


def axes(fig, x, top, w, h):
    """Place an axes in inches, measured from the top-left of the figure."""
    return fig.add_axes([x / WIDTH, 1 - (top + h) / HEIGHT, w / WIDTH, h / HEIGHT])


def label(fig, x, top, s, size=8, weight=False, color="black", align="left"):
    t = fig.text(x / WIDTH, 1 - top / HEIGHT, s, fontsize=size, color=color,
                 va="top", ha=align, linespacing=1.2)
    if weight:
        t.set_path_effects([pe.withStroke(linewidth=.24, foreground=color)])
    return t


def arrow(ax, start, stop):
    ax.add_patch(FancyArrowPatch(start, stop, arrowstyle="-|>", mutation_scale=8,
                                 shrinkA=0, shrinkB=0, lw=.8, color="black", clip_on=False))


def sweep_delays(episode, frame):
    """Match the known sweep at each microphone, relative to the earliest peak."""
    margin = 64
    peaks = []
    for mic in range(1, 17):
        path = episode / "unzipped_16channel" / f"A1-mic-{mic:02}.wav"
        wav, rate = sf.read(path, start=frame - margin, frames=len(REF) + 2 * margin)
        assert rate == FS and wav.ndim == 1
        peak = np.argmax(np.abs(correlate(wav, REF, mode="valid")))
        assert 0 < peak < 2 * margin
        peaks.append(peak)
    return (np.array(peaks) - min(peaks)) * 1000 / FS


def calibration_maps(fig, az):
    ep = DEFAULT_NIGHT / "episodes/A1"
    starts = {row["slot"]: row["start"]["frame"] for row in read_json(ep / "qc.json")["slots"]}
    slots = ["S02", "S07"]
    delays = [sweep_delays(ep, starts[slot]) for slot in slots]
    scale = Normalize(0, np.max(delays))
    colors = LinearSegmentedColormap.from_list("arrival", [BLUE, "#D4E6F3", "white"])
    label(fig, 3.03, SCENE_PLOT_TOP - .16, "Same test sound, one seat at a time", 8.6, True, align="center")
    for x0, slot, delay in zip([2.08, 3.22], slots, delays):
        ax = axes(fig, x0, SCENE_PLOT_TOP, SCENE_PLOT_HEIGHT, SCENE_PLOT_HEIGHT)
        ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal")
        ax.axis("off")
        ax.add_patch(Rectangle((-1.10,-1.10),2.20,2.20,fc="white",ec="black",lw=.8,clip_on=False))
        xy = POS / .063 * .80
        ax.scatter(*xy.T, s=41, c=delay, cmap=colors, norm=scale, edgecolors="black", linewidths=.55)
        theta = np.deg2rad(az[slot])
        direction = np.array([np.cos(theta), np.sin(theta)])
        tip = np.array([1.10 * np.sign(direction[0]), .42 * np.sign(direction[1])])
        source = tip + .59 * direction
        ax.add_patch(Circle(source, .24, fc=CORAL, ec="black", lw=.8, clip_on=False))
        ax.text(*source, str(int(slot[1:])), ha="center", va="center", fontsize=7.3)
        arrow(ax, source - .24 * direction, tip)
    bar = fig.colorbar(ScalarMappable(norm=scale,cmap=colors),
                       cax=axes(fig, 2.34, 1.51, 1.38, .05), orientation="horizontal",
                       ticks=[0, scale.vmax])
    bar.ax.set_xticklabels(["0 ms", f"+{scale.vmax:g} ms"])
    bar.ax.tick_params(labelsize=7, pad=1)
    label(fig, 3.03, 1.69, "Delay from first microphone", 7.7, align="center")


def excerpt_window():
    with (OUT / "pair_windows.csv").open() as stream:
        return next(row for row in csv.DictReader(stream)
                    if (row["seat_a"], row["seat_b"]) == ("2", "7"))


def replay_excerpt():
    """First scored A1 window for seats 2 and 7, and its enclosing lexical segments."""
    episode = DEFAULT_NIGHT / "episodes/A1"
    source = read_json(DEFAULT_NIGHT / "plan.json")["source"]
    program = read_json(DEFAULT_NIGHT.parent / "programs" / source / "program.json")
    assert program["sha256"] == read_json(episode / "episode.json")["program_sha256"]
    qc = read_json(episode / "qc.json")
    tick = int(excerpt_window()["end_frame"])
    seats, stable = reference(np.array([tick]), program, qc)
    assert stable[0] and (np.flatnonzero(seats[0]) + 1).tolist() == [2, 7]
    support = np.array([tick - BACK, tick - END_GAP]) / FS
    spans = []
    for seat in ("S02", "S07"):
        slot = next(r for r in qc["slots"] if r["slot"] == seat)
        person = next(r for r in program["participants"] if r["id"] == slot["participant"])
        first, last = person["markers_s"]
        rate = (slot["end"]["frame"] - slot["start"]["frame"]) / (last - first)
        lexical = np.array([(a, b) for a, b, is_word in person["segments_s"] if is_word])
        times = (slot["start"]["frame"] + rate * (lexical + program["content_start_s"] - first)) / FS
        interval, = times[(times[:, 0] <= support[0]) & (times[:, 1] >= support[1])]
        spans.append(interval)
    return program["source"]["icsi"], spans


def scene(fig):
    label(fig, .10, .07, "(a)  Localizing two talkers with 16 microphones", 10, True)
    ring_height = 1.30 * SCENE_PLOT_HEIGHT
    ring_top = SCENE_PLOT_TOP - (ring_height - SCENE_PLOT_HEIGHT) / 2
    ring = axes(fig, .43, ring_top, 1.54, ring_height)
    ring.set(xlim=(-1.3, 1.3), aspect="equal")
    ring.axis("off")
    ring.add_patch(Circle((0, 0), .96, fill=False, edgecolor=GRID, lw=.8))
    slots = read_json(DEFAULT_NIGHT / "episodes/A1/qc.json")["slots"]
    az = {slot["slot"]: slot["start"]["az"] for slot in slots}
    for k in range(1, 10):
        theta = np.deg2rad(az[f"S{k:02}"])
        x, y = .96 * np.cos(theta), .96 * np.sin(theta)
        ring.add_patch(Circle((x, y), .20, facecolor=CORAL if k in (2, 7) else "white",
                              edgecolor="black", lw=.8, clip_on=False))
        ring.text(x, y, str(k), ha="center", va="center", fontsize=7.8)
    heights = [.96 * np.sin(np.deg2rad(az[f"S{k:02}"])) for k in range(1, 10)]
    ring.set_ylim(min(heights) - .20, max(heights) + .20)
    ring.add_patch(Rectangle((-.26,-.26),.52,.52,fc="white",ec="black",lw=.8))
    mx, my = np.meshgrid(np.linspace(-.17,.17,4), np.linspace(-.17,.17,4))
    ring.scatter(mx,my,s=1.7,color="black")
    label(fig, 1.20, 1.61, "Active seats 2 and 7", 7.7, align="center")
    calibration_maps(fig, az)
    meeting, playback = replay_excerpt()
    start = max(lo for lo, hi in playback)
    stop = min(hi for lo, hi in playback)
    timeline = axes(fig, 4.65, SCENE_PLOT_TOP, 1.90, SCENE_PLOT_HEIGHT)
    legend = timeline.legend(
        handles=[Patch(facecolor=CORAL, edgecolor="black", linewidth=.8,
                       label=f"ICSI\n{meeting}\nreplay")],
        loc="upper right", borderaxespad=.35, fontsize=7,
        handlelength=.68, handletextpad=.26, borderpad=.23,
        frameon=True, fancybox=False, framealpha=1, edgecolor="black")
    legend.get_frame().set_linewidth(.8)
    lo, hi = np.floor(start * 10) / 10 - .05, np.ceil(stop * 10) / 10 + .10
    ticks = np.arange(np.ceil(lo * 5) / 5, hi, .2)
    timeline.set(xlim=(lo,hi), ylim=(-.55,1.55), yticks=[1,0], yticklabels=["Seat 2","Seat 7"],
                 xticks=ticks, xticklabels=[f"{t:.1f}" for t in ticks], xlabel="Recording time (s)")
    center = (start + stop) / 2
    timeline.axvspan(start, stop, fc=PALE_CORAL)
    for y, (lo,hi) in zip([1,0],playback):
        timeline.barh(y,hi-lo,left=lo,height=.37,fc=CORAL,ec="black",lw=.8)
    guide = timeline.get_xaxis_transform()
    for x in (start, stop):
        timeline.axvline(x,color="black",ls="--",lw=.7)
        timeline.plot([x,x], [1,1.16], transform=guide, clip_on=False, color="black", lw=.7)
    timeline.annotate("", xy=(stop,1.15), xytext=(start,1.15),
                      xycoords=guide, annotation_clip=False,
                      arrowprops=dict(arrowstyle="<->", lw=.8, shrinkA=0, shrinkB=0, color="black"))
    timeline.text(center,1.23,"Overlap interval",transform=guide,ha="center",va="bottom",fontsize=8.6)
    timeline.text(center,.53,f"{(stop-start)*1000:.0f} ms",fontsize=7,va="center",ha="center")


def score_panel(fig, x, heading, categories, values, selected, color, pale,
                *, omitted, upper_limit, ticks):
    label(fig, x, 1.96, heading, 9.6, True)
    low_end, high_start = omitted
    assert 0 < low_end < high_start < min(values) <= max(values) < upper_limit
    bottom = axes(fig, x + .37, 3.28, 2.84, .15)
    top = axes(fig, x + .37, 2.27, 2.84, 1.01)
    indices = np.arange(len(values))
    colors = [color if i in selected else pale for i in indices]
    for ax in (bottom, top):
        ax.set_xlim(-.55, len(values) - .45)
        ax.bar(indices, values, width=.64, color=colors, edgecolor="black", lw=.8)
    bottom.set(ylim=(0, low_end), yticks=[0], xticks=indices, xticklabels=categories)
    bottom.spines["top"].set_visible(False)
    top.set(ylim=(high_start, upper_limit), yticks=ticks, ylabel="Explained energy (%)")
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", bottom=False, labelbottom=False)
    top.grid(axis="y", color=GRID, alpha=.35, lw=.45)
    top.set_axisbelow(True)
    top.yaxis.set_label_coords(-.09, .43)

    # Mask the join with two parallel waves across all bars in print coordinates.
    phase = np.linspace(0, 1, 401)
    wave = .012 * np.sin(2 * np.pi * 5 * phase)
    top.fill_between(phase, wave - .018, wave + .018, transform=top.transAxes,
                     facecolor="white", edgecolor="none", clip_on=False, zorder=4)
    for offset in (-.018, .018):
        top.plot(phase, wave + offset, transform=top.transAxes, color="#484848",
                 lw=.55, clip_on=False, solid_capstyle="butt", zorder=5)
    for i, value in enumerate(values):
        top.annotate(f"{value:.1f}", (i, value), xytext=(0, 1.5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7,
                     bbox=dict(facecolor="white", edgecolor="none", pad=.2))
    return top


def results(fig):
    d = np.genfromtxt(OUT / "pair_windows.csv", delimiter=",", names=True)
    truth = np.column_stack([d["seat_a"],d["seat_b"]])
    ranked = np.sort(np.column_stack([d["ranked_first"],d["ranked_second"]]),axis=1)
    joint = np.column_stack([d["joint_a"],d["joint_b"]])
    adjacent = truth[:,1]-truth[:,0] == 1
    groups = [np.ones(len(d),bool),adjacent,~adjacent]
    label(fig,.10,4.10,"(d)  Exact-pair accuracy across the 45-minute replay",10, True)
    ax = axes(fig,.64,4.50,3.45,.90)
    ax.set(ylim=(0,106), yticks=[0,50,100], xticks=[0,1,2],
           xticklabels=[f"{s}\n({g.sum():,})" for s,g in zip(["All","Adjacent","Nonadjacent"],groups)],
           ylabel="Both correct (%)")
    ax.grid(axis="y",color=GRID,alpha=.35,lw=.45)
    ax.set_axisbelow(True)
    for pred,col,off in [(ranked,YELLOW,-.17),(joint,BLUE,.17)]:
        hit = (pred==truth).all(axis=1)
        for i,g in enumerate(groups):
            rate=100*hit[g].mean()
            ax.bar(i+off,rate,width=.30,fc=col,ec="black",lw=.8)
            ax.text(i+off,rate+1.4,f"{rate:.1f}",fontsize=7,ha="center",va="bottom")
    panel_legend(ax, loc="upper right", ncol=2,
                 handles=[Patch(fc=c, ec="black", lw=.8, label=s)
                          for c,s in [(YELLOW,"Individual"),(BLUE,"Joint")]])
    count = np.sum(ranked[:,1] - ranked[:,0] == 1)
    label(fig,4.44,4.53,f"{100*count/len(d):.1f}%",20,True)
    label(fig,4.45,4.94,"of individual predictions selected\nneighboring seats",9.2,True)
    label(fig,4.45,5.41,f"{count:,} of {len(d):,} windows, scored every 100 ms.\nA hit requires both annotated seats.",7.9)


def excerpt_ranking(method):
    window = excerpt_window()
    truth = (window["seat_a"], window["seat_b"])
    with (OUT / "excerpt_scores.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == method]
    assert all(r["end_frame"] == window["end_frame"] and
               (r["truth_a"], r["truth_b"]) == truth for r in rows)
    values = {r["candidate"]: float(r["explained_pct"]) for r in rows}
    assert len(values) == (9 if method == "individual" else 36)
    ranked = sorted(values, key=values.get, reverse=True)
    if method == "individual":
        assert ranked[:2] == [window["ranked_first"], window["ranked_second"]]
    else:
        assert ranked[0] == "+".join((window["joint_a"], window["joint_b"]))
    return values, ranked, truth


def show_prediction(ax, predicted, truth, match_color="black"):
    miss = set(predicted) != set(truth)
    relation = "≠" if miss else "="
    predicted_pair = " + ".join(f"Spk{seat}" for seat in predicted)
    true_pair = " + ".join(f"Spk{seat}" for seat in truth)
    outcome = f"Predicted ({predicted_pair}) {relation} GT ({true_pair})"
    color = RED if miss else match_color
    ax.text(.5, 1.035, outcome, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.6, color=color, path_effects=[pe.withStroke(linewidth=.24, foreground=color)],
            bbox=dict(facecolor="white", edgecolor="none", pad=.7))


def individual_scores(fig):
    values, ranked, truth = excerpt_ranking("individual")
    seats = sorted(values, key=int)
    predicted = ranked[:2]
    ax = score_panel(fig, .10, "(b)  Individual seat ranking", seats, [values[s] for s in seats],
                     {seats.index(s) for s in predicted}, YELLOW, "#FEF4CD",
                     omitted=(1, 50), upper_limit=90, ticks=[50, 60, 70, 80, 90])
    show_prediction(ax, predicted, truth)


def joint_scores(fig):
    values, ranked, truth = excerpt_ranking("joint")
    shown = ranked[:6]
    heading = f"(c)  Joint seat fitting (Top-{len(shown)} of {len(ranked)} Pairs)"
    predicted = ranked[0].split("+")
    ax = score_panel(fig, 3.67, heading, shown, [values[s] for s in shown],
                     {0}, BLUE, "#D4E6F3", omitted=(1, 90), upper_limit=101.5,
                     ticks=[90, 92, 94, 96, 98, 100])
    show_prediction(ax, predicted, truth, match_color=BLUE)


def export_panels(names=()):
    # Bounds in layout inches (left, top, width, height). Draw each panel
    # on its own canvas so its PDF contains only that panel's artwork.
    panels = [
        ("a-setup", scene, 0, 0, 7.10, 1.81),
        ("b-individual", individual_scores, .09, 1.945, 3.24, 1.645),
        ("c-joint", joint_scores, 3.66, 1.945, 3.24, 1.645),
        ("d-accuracy", results, 0, 4.01, 7.10, 1.89),
    ]
    for name, draw, left, top, width, height in panels:
        if names and name not in names:
            continue
        fig = plt.figure(figsize=(WIDTH, HEIGHT))
        draw(fig)
        bounds = Bbox.from_bounds(left, HEIGHT - top - height, width, height)
        for extension in ("pdf", "png"):
            fig.savefig(OUT / f"a1-localization-{name}.{extension}", bbox_inches=bounds, dpi=600)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", nargs="*", choices=("a-setup", "b-individual", "c-joint", "d-accuracy"),
                        help="export selected standalone panels, or all four when no names are given")
    args = parser.parse_args()
    setup(DEFAULT_FONT)
    if args.panels is not None:
        export_panels(args.panels)
        return
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    scene(fig)
    individual_scores(fig)
    joint_scores(fig)
    results(fig)
    save(fig,OUT,"a1-localization-experiment")


if __name__ == "__main__":
    main()
