"""Draw the adjacent-seat example using synchronized playback tracks."""

import csv
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
import numpy as np
import soundfile as sf

from quiet_speaker_figure import (
    BLUE, BLUE_EDGE, CORAL, DEFAULT_FONT, DEFAULT_NIGHT, HERE, INK, MUTED, RED,
    array_board, label, positions, setup,
)
from analyze import BACK, END_GAP


def playback_example(qc):
    # First overlapping window in the 12–24 dB bin with seat 2 louder than seat 3.
    with (HERE.parent / "obs1/pair_windows.csv").open() as stream:
        window = next(r for r in csv.DictReader(stream)
                      if (r["seat_a"], r["seat_b"], r["stronger_seat"]) == ("2", "3", "2")
                      and 12 <= float(r["level_gap_db"]) < 24)
    frame = int(window["end_frame"])
    source = json.loads((DEFAULT_NIGHT / "plan.json").read_text())["source"]
    program = DEFAULT_NIGHT.parent / "programs" / source
    people = json.loads((program / "program.json").read_text())["participants"]
    markers = {p["id"]: p["markers_s"] for p in people}
    waves = {}
    for seat in (2, 3):
        slot = next(s for s in qc["slots"] if s["slot"] == f"S{seat:02}")
        pid = slot["participant"]
        first, last = markers[pid]
        frames_per_second = (slot["end"]["frame"] - slot["start"]["frame"]) / (last - first)
        capture_bounds = frame - np.array([BACK, END_GAP])
        seconds = first + (capture_bounds - slot["start"]["frame"]) / frames_per_second
        with sf.SoundFile(program / f"{pid}.flac") as wav:
            start, stop = np.rint(seconds * wav.samplerate).astype(int)
            wav.seek(start)
            waves[seat] = wav.read(stop-start)
    gap = 10*np.log10(np.mean(waves[2]**2)/np.mean(waves[3]**2))
    np.testing.assert_allclose(gap, float(window["level_gap_db"]), atol=1e-6)
    return waves


def draw_signal(ax, source, target, samples, scale, color):
    # Preserve the common amplitude scale in points perpendicular to each ray.
    delta = target - source
    normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
    bins = np.array_split(samples, 130)
    base = source + np.linspace(0, 1, len(bins))[:, None] * delta
    high = np.array([max(0, b.max()) for b in bins])
    low = np.array([min(0, b.min()) for b in bins])
    bounds = np.vstack((base + high[:,None]*normal*scale,
                        (base + low[:,None]*normal*scale)[::-1]))
    ax.fill(*bounds.T, fc=color, ec=color, lw=.34, joinstyle="round")
    ax.plot(*np.vstack((source,target)).T, lw=.6, color=color, zorder=1)


def draw():
    setup(DEFAULT_FONT)
    qc = json.loads((DEFAULT_NIGHT / "episodes/A1/qc.json").read_text())
    waves = playback_example(qc)
    peak_scale = 8.2 / max(np.abs(w).max() for w in waves.values())

    width, height = 241, 145
    fig = plt.figure(figsize=(width/72, height/72), facecolor="white")
    ax = fig.add_axes([0,0,1,1], xlim=(0,width), ylim=(height,0), aspect="equal")
    ax.set_axis_off()
    label(ax, 6, 9, "Adjacent speakers with unequal playback levels", 11.5, emphasis=True)

    center = np.array([94.0, 83.0])
    rx, ry = 80, 50
    # Orient seat 1 at twelve o'clock, retaining the measured inter-seat angles.
    az = {int(s["slot"][1:]): s["start"]["az"] for s in qc["slots"]}
    seats = positions(center, rx, ry, {k: np.deg2rad(a-az[1]+90) for k, a in az.items()})
    ax.add_patch(Ellipse(center+[0,2.4], 2*rx, 2*ry, fc="#DDE5EA", ec="#8A9BA7", lw=.8))
    ax.add_patch(Ellipse(center, 2*rx, 2*ry, fc="#F6F8FA", ec="#81929E", lw=.8))

    for seat, color in [(2,BLUE), (3,CORAL)]:
        direction = seats[seat] - center
        direction /= np.linalg.norm(direction)
        draw_signal(ax, seats[seat] - 9*direction, center + 4*direction,
                    waves[seat], peak_scale, color)
    array_board(ax, *center, 34, hero=True)
    label(ax, center[0], center[1]+21, "UMA-16", 8.8, align="center", color=MUTED)

    for seat, (x, y) in seats.items():
        fill, edge, text = {
            2: (BLUE, BLUE_EDGE, "white"), 3: (CORAL, RED, INK),
        }.get(seat, ("white", "#8A9AA6", MUTED))
        active = seat in (2,3)
        ax.add_patch(Circle((x,y), 8.7 if active else 6.8, fc=fill, ec=edge, lw=.8))
        label(ax, x, y+.2, str(seat), 11.5 if active else 9,
              align="center", color=text, emphasis=active)
    for seat, description in [(2,"Louder voice"), (3,"Quieter voice")]:
        x, y = seats[seat]
        label(ax, x+12, y, description, 9.8, color=BLUE_EDGE if seat==2 else RED)

    out = HERE / "figures/obs2-adjacent-speakers-level-imbalance"
    fig.savefig(out.with_suffix(".pdf"), metadata={"Title": "Adjacent speakers with unequal playback levels"})
    fig.savefig(out.with_suffix(".png"), dpi=1200)
    plt.close(fig)


if __name__ == "__main__":
    draw()
