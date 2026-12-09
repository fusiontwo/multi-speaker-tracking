"""Compare the two Obs1 scoring rules on their shared measured excerpt."""
import argparse
import csv
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects, rcParams
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

from draw import BLUE, DEFAULT_FONT, OUT, YELLOW, save, setup


STEM = "a1-seat-fitting-geometry"
INK, RED, PALE_BLUE = "#203556", "#B83F3D", "#D4E6F3"


def projection_sketch(ax, joint, *, notation=False):
    """Two views of the same vector, with a line and a plane as fitting spaces."""
    ax.set(xlim=(-.02, 3.12), ylim=(-.16, 1.27), aspect="equal")
    ax.set_axis_off()
    origin = np.array([.18, .18])
    single_fit = np.array([1.85, .18])
    pair_fit = np.array([2.17, .65])
    observed = np.array([1.85, 1.10])
    fit = pair_fit if joint else single_fit
    if joint:
        # Parallel projection of a plane. The observation is above the plane.
        ax.add_patch(Polygon([[-.01,.10], [2.56,.10], [3.03,.79], [.46,.79]],
                             facecolor=PALE_BLUE, edgecolor="black", linewidth=.8))
        plane_label = (r"$\mathrm{span}(h_i,\,h_j)$" if notation else
                       r"Plane of seat patterns $h_i$ and $h_j$")
        ax.text(1.38, -.01, plane_label,
                ha="center", va="top")
    else:
        ax.plot([-.01, 2.90], [origin[1]] * 2, color="black", lw=.8)
        line_label = r"$\mathrm{span}(h_k)$" if notation else r"Line of seat pattern $h_k$"
        ax.text(1.38, -.01, line_label, ha="center", va="top")
        ax.plot([fit[0]-.080, fit[0]-.080, fit[0]], [fit[1], fit[1]+.080, fit[1]+.080],
                color="black", lw=.8)

    arrows = [(origin, observed, INK, 1.15), (origin, fit, BLUE if joint else YELLOW, 2.1)]
    if joint:
        # The two orthogonal components appear oblique in this 2-D rendering.
        arrows.extend([(origin, single_fit, YELLOW, 1.15), (single_fit, fit, BLUE, 1.15)])
    for start, tip, color, width in arrows:
        ax.add_patch(FancyArrowPatch(start, tip, arrowstyle="Simple,tail_width=.48,"
                                     "head_width=2.1,head_length=2.8",
                                     mutation_scale=width*2.1, lw=.8, ec="black", fc=color,
                                     shrinkA=0, shrinkB=0, zorder=3))
    residual_color = RED if notation else "black"
    ax.plot(*np.stack([fit, observed]).T, dashes=(2.6, 2.2), color=residual_color, lw=.8)
    ax.text(observed[0]-.02, observed[1]+.075, r"Recording $x$", ha="center", va="bottom")
    midpoint = (fit + observed)/2
    ax.text(midpoint[0]+.12, midpoint[1], "Residual", va="center", color=residual_color)
    if joint:
        ax.text(1.38, .30, "Joint fit", ha="center", va="center")
        ax.text(2.13, .37, "Extra fit", va="center")
    elif notation:
        ax.text(.99, .25, r"$â\,h_k$", ha="center", va="bottom")
    else:
        ax.text(fit[0]+.11, fit[1]+.07, "Closest fit", va="bottom")


def scores():
    with (OUT / "excerpt_scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    seats = {r["candidate"]: float(r["explained_pct"]) for r in rows if r["method"]=="individual"}
    pairs = {r["candidate"]: float(r["explained_pct"]) for r in rows if r["method"]=="joint"}
    assert set(seats) == {str(i) for i in range(1, 10)}
    assert set(pairs) == {f"{i}+{j}" for i, j in combinations(range(1, 10), 2)}
    assert len({(r["start_s"], r["stop_s"], r["truth_a"], r["truth_b"]) for r in rows}) == 1
    row = rows[0]
    actual = [row["truth_a"], row["truth_b"]]
    best_seats = sorted(seats, key=seats.get, reverse=True)[:2]
    best_pair = max(pairs, key=pairs.get)
    # This figure explains this particular disagreement between the two rules.
    assert actual == ["2", "7"] and best_seats == ["2", "3"] and best_pair == "2+7"
    duration = round(1000 * (float(row["stop_s"]) - float(row["start_s"])))
    return seats, pairs, duration


def emphasized_text(fig, x, y, label, color="black", **kwargs):
    # Match the existing panels' weight with the available regular face.
    # The top text layer keeps titles and outcomes selectable in the PDF.
    outline = fig.text(x, y, label, ha="center", color=color, **kwargs)
    outline.set_path_effects([patheffects.Stroke(linewidth=.26, foreground=color)])
    fig.text(x, y, label, ha="center", color=color, **kwargs)


def fit_objective(joint):
    return (r"$\min_{a,b}\;||\,x-a\,h_i-b\,h_j\,||^{2}$" if joint else
            r"$\min_{a}\;||\,x-a\,h_k\,||^{2}$")


def method_panel(joint, korean_family):
    fig = plt.figure(figsize=(3.05, 2.40))
    fig.add_artist(Rectangle((.013, .017), .974, .966, transform=fig.transFigure,
                             fill=False, edgecolor="black", linewidth=.8))
    heading = "(b)  Joint Fitting" if joint else "(a)  Individual Ranking"
    emphasized_text(fig, .5, .912, heading, va="center", fontsize=12)
    projection_sketch(fig.add_axes([.055, .340, .89, .48]), joint, notation=True)
    fig.text(.5, .240, fit_objective(joint), fontsize=13, ha="center", va="center")
    rule = ("36개 좌석 쌍을 평가해 최적의 한 쌍 선택" if joint else
            "9개 좌석을 개별 평가해 상위 2개 선택")
    fig.text(.5, .098, rule, fontsize=8.3, ha="center", va="center",
             fontfamily=["Times New Roman", korean_family])
    suffix = "b-joint" if joint else "a-individual"
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"a1-seat-fitting-method-{suffix}.{ext}", dpi=1200)
    plt.close(fig)


def figure(sketches_only=False, method_panels=False, korean_font=None):
    setup(DEFAULT_FONT)
    rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
                     "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
                     "mathtext.cal": "Times New Roman", "mathtext.fallback": None})
    if method_panels:
        korean_family = "Pretendard"
        if korean_font is not None:
            font_manager.fontManager.addfont(korean_font)
            korean_family = font_manager.FontProperties(fname=korean_font).get_name()
        for joint in (False, True):
            method_panel(joint, korean_family)
        return
    if sketches_only:
        for joint, suffix in [(False, "a-individual"), (True, "b-joint")]:
            fig = plt.figure(figsize=(2.47, 1.24))
            ax = fig.add_axes([.015, .05, .97, .89])
            projection_sketch(ax, joint)
            fig.savefig(OUT / f"{STEM}-{suffix}.pdf")
            fig.savefig(OUT / f"{STEM}-{suffix}.png", dpi=1200)
            plt.close(fig)
        return
    seats, pairs, duration = scores()
    fig = plt.figure(figsize=(7.1, 3.88))
    for joint, x0 in [(False, 0), (True, .505)]:
        center = x0 + .245
        title = "(b)  Joint seat fitting" if joint else "(a)  Individual seat ranking"
        emphasized_text(fig, center, .975, title, va="top", fontsize=11)
        rule = "Fit all 36 pairs and keep the best pair" if joint else "Fit all 9 seats separately and keep the best two"
        fig.text(center, .916, rule, ha="center", va="center", fontsize=9)
        sketch = fig.add_axes([x0+.025, .604, .462, .285])
        projection_sketch(sketch, joint)
        fig.text(center, .559, fit_objective(joint), ha="center", va="center", fontsize=12)

    fig.text(.5, .477, "Explained energy (%) = 100 × (1 − residual energy / recorded energy)",
             ha="center", va="center", fontsize=9)
    measured = f"Measured example   ·   {duration} ms of UMA-16 audio   ·   Active seats 2 and 7"
    caption = fig.text(.5, .408, measured, ha="center", va="center",
                       fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=4))
    caption.set_zorder(3)
    fig.add_artist(plt.Line2D([.019, .981], [.408, .408], transform=fig.transFigure,
                              color="black", lw=.8, zorder=1))

    axes = [fig.add_axes([.093, .169, .377, .186]), fig.add_axes([.602, .169, .377, .186])]
    left, right = axes
    candidates = ["2", "3", "7"]
    left.barh([2, 1, 0], [seats[k] for k in candidates], height=.46,
              color=YELLOW, edgecolor="black", linewidth=.8)
    for y, k in zip([2, 1, 0], candidates):
        left.text(seats[k]+1.5, y, f"{seats[k]:.2f}", ha="left", va="center")
    left.set(xlim=(0,100), ylim=(-.45,2.45), yticks=[2,1,0],
             yticklabels=[f"Seat {k}" for k in candidates], xticks=[0,25,50,75,100],
             xlabel="Recording energy explained by one seat (%)")

    second_seats = ["3", "7"]
    gain = [pairs[f"2+{s}"] - seats["2"] for s in second_seats]
    right.barh([1, 0], gain, height=.32, color=BLUE, edgecolor="black", linewidth=.8)
    for y, value in zip([1, 0], gain):
        right.text(value+.35, y, f"+{value:.2f}", ha="left", va="center")
    right.set(xlim=(0,20), ylim=(-.50,1.50), yticks=[1,0],
              yticklabels=[f"Seats 2 + {s}" for s in second_seats], xticks=[0,5,10,15,20],
              xlabel="Extra energy explained beyond seat 2 (percentage points)")
    for ax in axes:
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", labelsize=7.8)
    for x, result, color in [(.245, "Selected 2 + 3  ·  Missed seat 7", RED),
                             (.750, f"Selected 2 + 7  ·  {pairs['2+7']:.2f}% explained", INK)]:
        emphasized_text(fig, x, .034, result, color=color, fontsize=10, va="center")
    save(fig, OUT, STEM)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sketches-only", action="store_true",
                      help="Export the individual and joint vector diagrams separately.")
    mode.add_argument("--method-panels", action="store_true",
                      help="Export each diagram with its least-squares objective and decision rule.")
    parser.add_argument("--korean-font", help="Font file for the Korean decision rule.")
    figure(**vars(parser.parse_args()))
