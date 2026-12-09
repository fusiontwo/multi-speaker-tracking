"""Draw the six seat-localization panels with one shared three-microphone example."""
import argparse
import csv
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Arc, FancyBboxPatch, Patch, Polygon, Rectangle

from draw import BLUE, DEFAULT_FONT, OUT, YELLOW, panel_legend, setup
from draw_fitting_geometry import INK, RED, scores


DEST = OUT / "seat-fitting-walkthrough"
SIZE = (6.35, 2.82)
MICS = (39, 61, 83)
GREY, LIGHT, PALE_RED, PALE_YELLOW = "#C5C5C5", "#F3F3F3", "#FDE3E2", "#FEF4CD"
SIGNATURES = {2: np.array([1, 1, 0]), 3: np.array([2, 1, 0]), 7: np.array([0, 0, 1])}
SOURCE_2 = 2 * SIGNATURES[2]
SOURCE_7 = SIGNATURES[7]
OBSERVED = SOURCE_2 + SOURCE_7


def label(ax, x, y, text, size=10, *, align="center", color="black", strong=False):
    style = dict(fontsize=size, ha=align, va="center", color=color, zorder=6)
    if strong:
        outline = ax.text(x, y, text, **style)
        outline.set_path_effects([patheffects.Stroke(linewidth=.22, foreground=color)])
    ax.text(x, y, text, **style)


def box(ax, x, y, w, h, fill, edge="none", lw=.8):
    ax.add_patch(Rectangle((x,y), w,h, facecolor=fill, edgecolor=edge, linewidth=lw))


def page(title, source="Illustration · 3 microphones"):
    fig = plt.figure(figsize=SIZE)
    ax = fig.add_axes([0,0,1,1], xlim=(0,100), ylim=(0,44))
    ax.set_axis_off()
    label(ax, 2.8, 40.5, title, 14, align="left", strong=True)
    label(ax, 97.2, 40.5, source, 8.6, align="right", color="#404040")
    return fig, ax


def microphone(ax, x, y):
    ax.add_patch(FancyBboxPatch((x-.55,y-.75),1.1,1.95,
                                boxstyle="round,pad=0,rounding_size=.52",
                                ec=INK, fc="white", lw=.8))
    ax.add_patch(Arc((x,y),1.85,2.35,theta1=180,theta2=360,color=INK,lw=.8))
    ax.plot([x,x],[y-1.16,y-1.62],color=INK,lw=.8)
    ax.plot([x-.55,x+.55],[y-1.62]*2,color=INK,lw=.8)


def mic_headings(ax):
    for i, x in enumerate(MICS, start=1):
        microphone(ax, x-5.0, 34.4)
        label(ax, x+1.0, 34.4, f"Mic {i}", 10, strong=True)


def speaker(ax, x, y):
    ax.add_patch(Polygon([(x,y-.65),(x+.85,y-.65),(x+2.0,y-1.55),
                          (x+2.0,y+1.55),(x+.85,y+.65),(x,y+.65)],
                         closed=True, fc=INK, ec="black", lw=.8))
    ax.add_patch(Arc((x+1.92,y),2.2,3.0,theta1=-52,theta2=52,color=INK,lw=.8))


def num(value):
    return f"{round(float(value), 2):g}" if abs(value) > 1e-9 else "0"


def unit_signal(ax, center, y, value, color):
    # Each square is one amplitude unit. An open zero is written explicitly.
    side = 2.30
    for i in range(int(value)):
        box(ax, center-5.3+i*(side+.46), y-side/2, side, side, color, "black")
    label(ax, center+3.8, y, num(value), 13, strong=True)


def calibration():
    fig, ax = page("(a) How each seat sounds across the array")
    mic_headings(ax)
    label(ax, 5.4, 34.4, "Same test sound at each seat", 9.2, align="left")
    box(ax,3.6,7.8,92.8,23.3,"white","black")
    for (seat, pattern), y in zip(SIGNATURES.items(), (27.3,19.6,11.9)):
        speaker(ax, 5.4, y)
        label(ax, 10.0, y, f"Seat {seat}", 11.5, align="left")
        for x,v in zip(MICS, pattern):
            unit_signal(ax,x,y,v,"#9AC7E6")
    label(ax, 50, 4.25, "Mics 1 and 2 pick up seats 2 and 3. Mic 3 picks up only seat 7.", 10)
    return fig


def mixture():
    fig, ax = page("(b) Two voices in one recording")
    mic_headings(ax)
    label(ax, 4.8, 24.6, "Seat 2 + seat 7", 10.5, align="left", strong=True)
    label(ax, 4.8, 20.8, "2 × seat 2 pattern + 1 × seat 7 pattern", 8.0, align="left")
    for x, a, b in zip(MICS, SOURCE_2, SOURCE_7):
        box(ax, x-6.2, 22.0, 4.7, 5.1, PALE_YELLOW, "black")
        box(ax, x+1.5, 22.0, 4.7, 5.1, "#D4E6F3", "black")
        label(ax, x-3.85, 24.55, num(a), 14)
        label(ax, x, 24.55, "+", 13)
        label(ax, x+3.85, 24.55, num(b), 14)
        ax.annotate("", xy=(x,16.4), xytext=(x,20.7),
                    arrowprops=dict(arrowstyle="-|>",color=INK,lw=.8,mutation_scale=8))
    box(ax, 3.6, 9.7, 92.8, 5.9, LIGHT, "black")
    label(ax, 5.1, 12.65, "Recording", 11, align="left", strong=True)
    for x,v in zip(MICS,OBSERVED):
        label(ax,x,12.65,num(v),15,strong=True)
    label(ax, 50, 4.25, "Each microphone records the sum. Both methods receive the same three values (2, 2, 1).", 10)
    return fig


def fit(candidate):
    basis = np.column_stack([SIGNATURES[k] for k in candidate])
    coefficients = np.linalg.lstsq(basis, OBSERVED, rcond=None)[0]
    fitted = basis @ coefficients
    residual = OBSERVED - fitted
    pct = 100 * (1 - residual @ residual / (OBSERVED @ OBSERVED))
    return coefficients, fitted, pct


def meter(ax, center, y, recorded, fitted=None, color=INK):
    # The same reference length stays visible above and below the fitted strip.
    start, scale = center-7.3, 3.73
    box(ax,start,y-1.12,recorded*scale,2.24,GREY,"#555555",.65)
    if fitted is not None and fitted > 1e-7:
        box(ax,start,y-.66,fitted*scale,1.32,color,"black",.65)
    value = recorded if fitted is None else fitted
    miss = fitted is not None and not np.isclose(fitted, recorded)
    label(ax, center+5.3, y, num(value), 12, color=RED if miss else "black", strong=True)


def compare_fits(joint):
    title = "(d) Joint seat fitting" if joint else "(c) Individual seat ranking"
    fig, ax = page(title)
    example = ("Fit seats 2 and 7 together     (2, 2, 0) + (0, 0, 1) = (2, 2, 1)" if joint else
               "Best fit for seat 3 alone     1.2 × (2, 1, 0) = (2.4, 1.2, 0)")
    label(ax,50,37.4,example,8.7)
    label(ax,4.8,34.4,"Select the best pair" if joint else "Select the top two seats",9.2,align="left")
    mic_headings(ax)
    # Direct keys share the framed data region with the gray and color marks.
    box(ax,3.6,7.0,92.8,25.6,"white","black")
    box(ax,3.75,27.0,92.5,5.45,LIGHT)
    ax.plot([3.6,96.4],[27.0]*2,color="black",lw=.8)
    box(ax,5.3,29.10,2.05,1.42,GREY,"#555555",.65)
    label(ax,8.3,29.8,"Recording",10,align="left")
    for x, value in zip(MICS, OBSERVED):
        meter(ax,x,29.8,value)
    color = BLUE if joint else YELLOW
    candidates = list(combinations(SIGNATURES,2 if joint else 1))
    for y, keys in zip((23.4,16.9,10.4), candidates):
        coefficients, fitted, pct = fit(keys)
        name = " + ".join(f"{num(weight)} × seat {seat}" for weight, seat in zip(coefficients, keys))
        box(ax,5.3,y+.37,2.05,1.32,color,"black",.65)
        label(ax,8.3,y+1.0,name,10.2,align="left",strong=True)
        label(ax,8.3,y-1.45,f"{pct:.1f}% of energy explained",8.1,align="left")
        for x, obs, value in zip(MICS,OBSERVED,fitted):
            meter(ax,x,y,obs,value,color)
    if joint:
        label(ax,50,3.25,"Seats 2 and 7 match all three values. Seat 7 supplies the missing signal at mic 3.",10.3,color=INK,strong=True)
    else:
        label(ax,50,3.25,"Seats 2 and 3 rank highest. Both predict 0 at mic 3, where the recording is 1.",10.3,color=RED,strong=True)
    return fig


def explained_energy():
    fig, ax = page("(e) Why seat 2 explains 88.9% of the energy")
    _, fitted, pct = fit((2,))
    units = OBSERVED**2
    captured = np.rint(fitted**2).astype(int)
    assert np.array_equal(captured, [4,4,0])
    label(ax, 50, 34.0, "Recording  (2, 2, 1)          Seat 2 fit  (2, 2, 0)", 10.3)
    # A continuous nine-unit strip exposes the shared denominator visually.
    left, step = 12.7, 8.3
    at = 0
    for i, (n, matched) in enumerate(zip(units, captured)):
        group = left+(at+n/2)*step
        label(ax,group,28.1,f"Mic {i+1}",9.7,strong=True)
        label(ax,group,24.8,f"{OBSERVED[i]}² = {n}",11)
        for k in range(n):
            box(ax,left+(at+k)*step,18.4,step-.18,4.45,YELLOW if k<matched else PALE_RED,"black")
        at += n
    boundary = left+captured.sum()*step
    end = left+units.sum()*step
    for lo,hi,word,c in [(left,boundary-.18,"8 units explained",INK),(boundary,end-.18,"1 unexplained",RED)]:
        ax.plot([lo,lo,hi,hi],[17.4,16.5,16.5,17.4],lw=.8,color=c)
        label(ax,(lo+hi)/2,13.9,word,10.2,color=c,strong=True)
    label(ax,50,6.0,f"Explained energy / recorded energy  =  {captured.sum()} / {units.sum()}  =  {pct:.1f}%",13,strong=True)
    return fig


def measured_excerpt():
    seats, pairs, _ = scores()
    with (OUT / "excerpt_scores.csv").open() as stream:
        window = next(csv.DictReader(stream))
    fig, ax = page("(f) What a second seat adds", "Measured · 16-microphone UMA-16 recording")
    label(ax, 50, 35.25,
          f"ICSI Bmr031 replay   ·   {float(window['start_s']):.3f}–{float(window['stop_s']):.3f} s"
          f"   ·   Active seats {window['truth_a']} and {window['truth_b']}", 9.5)
    chart = fig.add_axes([.155, .194, .572, .549])
    base = seats["2"]
    row_names = ["Seat 2", "Seat 3", "Seat 7", "Seats 2 + 3", "Seats 2 + 7"]
    positions = [4.1, 3.15, 2.2, .95, 0]
    single = [seats["2"], seats["3"], seats["7"], base, base]
    extra = [0, 0, 0, pairs["2+3"] - base, pairs["2+7"] - base]
    chart.barh(positions, single, height=.48, color=YELLOW, edgecolor="black", linewidth=.8)
    chart.barh(positions[-2:], extra[-2:], left=base, height=.48, color=BLUE,
               edgecolor="black", linewidth=.8)
    chart.axhline(1.55, color="#9A9A9A", linewidth=.5)
    chart.set(xlim=(0,100), ylim=(-.52,5.55), yticks=positions, yticklabels=row_names,
              xticks=[0,25,50,75,100], xlabel="Recorded energy explained (%)")
    chart.tick_params(axis="y", length=0, pad=4, labelsize=9)
    chart.tick_params(axis="x", labelsize=8)
    panel_legend(chart, loc="upper center", ncols=2, fontsize=7.7, borderaxespad=.25,
                 handles=[Patch(fc=YELLOW, ec="black", lw=.8, label="One seat alone"),
                          Patch(fc=BLUE, ec="black", lw=.8, label="Added by second seat")])
    # Keep endpoint labels aligned even for nearly identical bar lengths.
    col = chart.get_yaxis_transform()
    for x, heading in [(1.12, "Total (%)"), (1.34, "Gain over seat 2\n(percentage points)")]:
        chart.text(x, 5.05, heading, transform=col, fontsize=8.5, ha="center", va="center")
    for y, alone, gain in zip(positions, single, extra):
        chart.text(1.12, y, f"{alone+gain:.2f}", transform=col, ha="center", va="center", fontsize=10)
        if gain:
            chart.text(1.34, y, f"+{gain:.2f}", transform=col, ha="center",
                       va="center", fontsize=10, color=INK)
    label(ax, 50, 2.2, "Seat 3 scores higher alone. Seat 7 explains more of the energy left after fitting seat 2.", 10.3)
    return fig


def main():
    setup(DEFAULT_FONT)
    DEST.mkdir(exist_ok=True)
    pages = [("a-seat-signatures", calibration), ("b-recording", mixture),
             ("c-individual-ranking", lambda: compare_fits(False)),
             ("d-joint-fitting", lambda: compare_fits(True)),
             ("e-explained-energy", explained_energy), ("f-measured-replay", measured_excerpt)]
    with PdfPages(DEST / "all-six.pdf") as book:
        for name, draw_page in pages:
            fig = draw_page()
            fig.savefig(DEST / f"{name}.pdf")
            fig.savefig(DEST / f"{name}.png",dpi=1200)
            book.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--korean-font", help=argparse.SUPPRESS)  # Legacy render commands.
    parser.parse_args()
    main()
