"""Draw the paper schematic of a quieter talker's localization in Obs2."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, PathPatch, Polygon
from matplotlib.path import Path as MplPath
import matplotlib.patheffects as effects
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "baseline/observations/uma16-n01"))
from paper_figures import DEFAULT_FONT, DEFAULT_NIGHT, setup

BLUE, BLUE_EDGE = "#2781C5", "#185F90"
CORAL, RED = "#F9716E", "#A43F3A"
NAVY, INK = "#203556", "#17222D"
MUTED, SILVER = "#52616C", "#AFBBC2"
FOUR_MICS = {(0, 3), (1, 1), (2, 2), (3, 3)}  # Positions in the supplied schematic.


def label(ax, x, y, value, size, *, color=INK, align="left", emphasis=False):
    style = dict(ha=align, va="center", fontsize=size, color=color, linespacing=1.04)
    if emphasis:
        ax.text(x, y, value, **style,
                path_effects=[effects.Stroke(linewidth=.30, foreground=color)])
    ax.text(x, y, value, **style)


def facet(ax, vertices, fill, edge=INK, lw=.8):
    ax.add_patch(Polygon(vertices, closed=True, facecolor=fill, edgecolor=edge,
                         linewidth=lw, joinstyle="round"))


def array_board(ax, cx, cy, size, selected=None, hero=False):
    """Axonometric view. The row/column indexing corresponds to the mask in the reference."""
    u = np.array([.80, .29]) * size
    v = np.array([-.54, .47]) * size
    center = np.array([cx, cy])
    top = [center + i*u + j*v for i, j in [(-.5,-.5), (.5,-.5), (.5,.5), (-.5,.5)]]
    depth = np.array([0, size*.095])
    facet(ax, [top[1], top[2], top[2]+depth, top[1]+depth], "#9CAFBF")
    facet(ax, [top[2], top[3], top[3]+depth, top[2]+depth], "#CAD5DD")
    facet(ax, top, "#EAF0F3" if hero else "#F1F5F7")
    for row in range(4):
        for col in range(4):
            pt = center + (.213*(col-1.5))*u + (.213*(row-1.5))*v
            used = selected is None or (row, col) in selected
            ax.add_patch(Ellipse(pt, size*.107, size*.073,
                                 fc=NAVY if used else "white", ec=NAVY if used else "#9EAEB9",
                                 lw=.8 if not hero else .46))
    # Registration holes distinguish the board outline from the channels.
    for i,j in [(-.45,-.45), (.45,-.45), (.45,.45), (-.45,.45)]:
        ax.add_patch(Ellipse(center+i*u+j*v, size*.030, size*.020, fc="white", ec="#667783", lw=.32))


def replay_speaker(ax, foot, facing, color, pale, edge):
    """A playback loudspeaker, anchored at its seat on the ring."""
    def xy(u, v):
        return (foot[0] + facing*u, foot[1] + v)

    front = [xy(-6,-22), xy(7,-19), xy(7,0), xy(-6,-3)]
    facet(ax, [xy(-10,-19), xy(-6,-22), xy(-6,-3), xy(-10,0)], pale)
    facet(ax, [xy(-10,0),xy(-6,-3),xy(7,0),xy(3,3)], pale)
    facet(ax, front, pale)
    for u,v,w in [(.7,-15.8,4),(.7,-7.4,8)]:
        center = xy(u,v)
        ax.add_patch(Ellipse(center,w*.85,w,angle=-facing*14,fc=color,ec=edge,lw=.8))
        ax.add_patch(Ellipse(center,w*.33,w*.39,fc=edge,ec="none"))


def voice(ax, start, end, peak, color, phase):
    """Stylized speech, drawn along the source-to-array direction at a common scale."""
    start, end = np.asarray(start), np.asarray(end)
    delta = end - start
    normal = np.array([-delta[1],delta[0]]) / np.linalg.norm(delta)
    t = np.linspace(0,1,850)
    env = (np.sin(np.pi*t)**.8) * (.07 + .93*np.sin(1.72*np.pi*t + phase)**2)
    phi = 2*np.pi*(13*t + .23*np.sin(3*np.pi*t+phase))
    wave = env * (np.sin(phi) + .18*np.sin(2*phi+.8))
    path = start[:,None] + delta[:,None]*t + normal[:,None]*peak*wave / abs(wave).max()
    ax.plot(*path, lw=.92, color=color, solid_capstyle="round", solid_joinstyle="round")


def seat_positions():
    qc = json.loads((DEFAULT_NIGHT / "episodes/A1/qc.json").read_text())
    # A common viewing angle for the recording scene and both result maps.
    return {int(s["slot"][1:]): np.deg2rad(s["start"]["az"] + 88) for s in qc["slots"]}


def positions(center, rx, ry, angles):
    x, y = center
    return {seat: np.array([x + rx*np.cos(theta), y - ry*np.sin(theta)])
            for seat, theta in angles.items()}


def recording(ax, angles):
    x, y = 103, 93
    rx, ry = 79, 37
    ax.add_patch(Ellipse((x, y+2.7), 2*rx, 2*ry, fc="#DDE5EA", ec="#94A4AF", lw=.8))
    ax.add_patch(Ellipse((x,y), 2*rx, 2*ry, fc="#F6F8FA", ec="#81929E", lw=.8))
    seats = positions((x,y), rx, ry, angles)
    for seat, point in seats.items():
        if seat not in (2,7):
            ax.add_patch(Ellipse(point, 6.1, 3.6, fc="white", ec="#81929E", lw=.8))
    # Both voices arrive at the same physical board. No separated waveform is an input.
    voice(ax, seats[2]+[8,-6], (x-11,y-5), 5.8, BLUE, .25)
    voice(ax, seats[7]+[-8,-6], (x+10,y+3), 2.4, CORAL, .86)
    replay_speaker(ax, seats[2], 1, BLUE, "#D4E6F3", BLUE_EDGE)
    replay_speaker(ax, seats[7], -1, CORAL, "#FDE3E2", RED)
    array_board(ax, x, y, 22, hero=True)

    label(ax, 8, 30.5, "Seat 2", 11.5, color=BLUE_EDGE, emphasis=True)
    label(ax, 8, 42.5, "Louder voice", 8.8)
    label(ax, 186, 135, "Seat 7", 11.5, color=RED, align="right", emphasis=True)
    label(ax, 186, 147, "Quieter voice", 8.8, align="right")
    ax.plot([x-6, 89, 84], [y+8, 109, 109], color=MUTED, lw=.6)
    label(ax, 82, 109, "UMA-16", 8.6, align="right", color=MUTED)


def arrow(ax, x1, x2, y):
    ax.add_patch(FancyArrowPatch((x1,y), (x2,y), arrowstyle="-|>", mutation_scale=7.5,
                                 shrinkA=0, shrinkB=0, lw=.8, color=INK))


def split(ax):
    # Rounded elbows, with a single input junction for both microphone choices.
    y0, stem = 90, 207
    ax.plot([188,stem], [y0,y0], lw=.8, color=INK)
    for target in [49,119]:
        sign = np.sign(target-y0)
        pts = [(stem,y0), (stem,target-sign*5), (stem,target), (stem+5,target)]
        path = MplPath(pts, [MplPath.MOVETO,MplPath.LINETO,MplPath.CURVE3,MplPath.CURVE3])
        ax.add_patch(PathPatch(path, ec=INK, fc="none", lw=.8))
        arrow(ax, stem+5, 235, target)
    ax.add_patch(Circle((stem,y0), 1.65, ec="none", fc=INK))


def recovery_map(ax, x, y, angles, quiet_found):
    rx, ry = 27.5, 17.6
    ax.add_patch(Ellipse((x,y), rx*2, ry*2, fc="white", ec=SILVER, lw=.8))
    seats = positions((x,y), rx, ry, angles)
    for seat, pt in seats.items():
        if seat not in (2,7):
            ax.add_patch(Circle(pt, 1.8, fc="white", ec="#929EA6", lw=.65))
    for seat, fill, edge, found in [(2,BLUE,BLUE_EDGE,True),(7,CORAL,RED,quiet_found)]:
        cx, cy = seats[seat]
        ax.add_patch(Circle((cx,cy), 7.1, fc=fill if found else "white",
                            ec=edge, lw=.8, linestyle="-" if found else (0,(2.0,1.4))))
        label(ax, cx, cy+.2, str(seat), 10, align="center",
              color=("white" if seat==2 else INK) if found else RED, emphasis=True)


def draw():
    setup(DEFAULT_FONT)
    width, height = 483, 155
    fig = plt.figure(figsize=(width/72, height/72), facecolor="white")
    ax = fig.add_axes([0,0,1,1], xlim=(0,width), ylim=(height,0), aspect="equal")
    ax.set_axis_off()
    angles = seat_positions()
    for x, text in [(7,"(a)  Overlapping speech"), (219,"(b)  Microphone selection"),
                    (357,"(c)  Active seats located")]:
        label(ax, x, 9.5, text, 11.5, emphasis=True)

    recording(ax, angles)
    split(ax)
    for y, subset, method, outcome, found in [
        (49, None, "All 16 microphones", "Seat 7 missed", False),
        (119, FOUR_MICS, "Model selects 4", "Seat 7 located", True),
    ]:
        array_board(ax, 269, y-1, 41, subset)
        label(ax, 269, y+24, method, 10, align="center")
        arrow(ax, 304, 337, y)
        recovery_map(ax, 374, y, angles, found)
        label(ax, 409, y, outcome, 10.3, color=NAVY if found else RED, emphasis=True)

    out = HERE / "figures" / "obs2-quieter-speaker-localization"
    fig.savefig(out.with_suffix(".pdf"),
                metadata={"Title": "Localizing a quieter speaker with adaptive microphone selection"})
    fig.savefig(out.with_suffix(".png"), dpi=1200)
    plt.close(fig)


if __name__ == "__main__":
    draw()
