"""Compare a fixed square of four microphones with the slide's proximity example."""

from math import dist

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from quiet_speaker_figure import BLUE_EDGE, DEFAULT_FONT, HERE, INK, label, setup


def person(ax, x, y, *, active=False):
    edge = BLUE_EDGE if active else "#84929B"
    face = "#D4E6F3" if active else "white"
    ax.add_patch(Circle((x, y-3.4), 3.45, fc=face, ec=edge, lw=.8))
    shoulder = MplPath(
        [(x-7.1, y+8.0), (x-7.1, y+5.1), (x-7.1, y+3.0), (x-3.4, y+1.4),
         (x, y+1.4), (x+3.4, y+1.4), (x+7.1, y+3.0), (x+7.1, y+5.1),
         (x+7.1, y+8.0)],
        [MplPath.MOVETO, MplPath.LINETO] + [MplPath.CURVE4]*6 + [MplPath.LINETO],
    )
    ax.add_patch(PathPatch(shoulder, fill=False, ec=edge, lw=.8, capstyle="round"))


def draw_scene(ax, centers, speaker, selected, *, fixed):
    ax.add_patch(FancyBboxPatch((36.5, 47.5), 85, 85, boxstyle="round,pad=0,rounding_size=4",
                                fc="#F4F7F9", ec=INK, lw=.8))
    if fixed:
        ax.add_patch(Rectangle((59, 70), 40, 40, fc="#D4E6F3", ec=BLUE_EDGE, lw=.8))
    for ch, (x, y) in centers.items():
        picked = ch in selected
        ax.add_patch(Circle((x, y), 7.6, fc=BLUE_EDGE if picked else "white",
                            ec=INK if picked else "#94A4AF", lw=.8))
        label(ax, x, y+.1, str(ch), 9.2, align="center", color="white" if picked else INK)

    person(ax, *speaker, active=True)
    label(ax, speaker[0]+12, 32, "Active speaker", 8.8, color=BLUE_EDGE)
    for radius in (4.5, 7.1):
        ax.add_patch(Arc((speaker[0]+4, speaker[1]-2), 2*radius, 2*radius, theta1=9, theta2=58,
                         ec=BLUE_EDGE, lw=.8))
    person(ax, 20, 84)
    person(ax, 138, 118)


def draw():
    setup(DEFAULT_FONT)
    panel_width, height = 166, 137
    fig = plt.figure(figsize=(2*panel_width/72, height/72), facecolor="white")
    # Channels follow the row-major numbering of the reference schematic.
    centers = {i+1: (49+20*(i % 4), 60+20*(i // 4)) for i in range(16)}
    speaker = (89, 34.5)
    nearest = set(sorted(centers, key=lambda ch: dist(centers[ch], speaker))[:4])
    assert nearest == {2, 3, 4, 7}
    panels = [("(a)  Fixed Channel", {6, 7, 10, 11}), ("(b)  Adaptive Channel Manipulation", nearest)]
    for i, (title, selected) in enumerate(panels):
        ax = fig.add_axes([i/2, 0, .5, 1], xlim=(0, panel_width), ylim=(height, 0), aspect="equal")
        ax.set_axis_off()
        label(ax, panel_width/2, 9, title, 10.6, align="center", emphasis=True)
        draw_scene(ax, centers, speaker, selected, fixed=i == 0)

    out = HERE / "figures/obs2-quality-based-microphone-selection"
    fig.savefig(out.with_suffix(".pdf"), metadata={"Title": "Fixed Channel and Adaptive Channel Manipulation"})
    fig.savefig(out.with_suffix(".png"), dpi=1200)
    plt.close(fig)


if __name__ == "__main__":
    draw()
