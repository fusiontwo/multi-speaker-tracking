"""Draw the deployed ridge selector on the same held-out window as the Obs2 overview."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
import numpy as np

import experiment as e
from evaluate import RT
from overview import OUT, measured_example
from quiet_speaker_figure import CORAL, INK, NAVY, arrow, label
from paper_figures import DEFAULT_FONT, setup


def channel_layout():
    # Each cell occupies one physical position and uses the same linear power scale.
    _, cols = np.unique(e.POS[:, 0], return_inverse=True)
    _, rows = np.unique(-e.POS[:, 1], return_inverse=True)
    channel = np.empty((4, 4), dtype=int)
    channel[rows, cols] = np.arange(len(e.POS))
    return channel


def power_map(fig, width, height, power, channel):
    relative = power[channel] / power.max()
    cmap = LinearSegmentedColormap.from_list("microphone_power", ["white", "#9AC8E6", NAVY])

    side = 61
    bottom = (height - 21 - side) / height
    grid = fig.add_axes([16/width, bottom, side/width, side/height])
    grid.pcolormesh(np.arange(5), np.arange(5), relative, cmap=cmap, vmin=0, vmax=1,
                    edgecolors="white", linewidth=.6, shading="flat")
    grid.set(xlim=(0, 4), ylim=(4, 0), aspect="equal", xticks=[], yticks=[])
    for row, col in np.ndindex(channel.shape):
        value = relative[row, col]
        grid.text(col+.5, row+.5, str(channel[row, col]+1), ha="center", va="center",
                  fontsize=9, color="white" if value > .67 else "black")

    scale = fig.add_axes([83/width, bottom, 5/width, side/height])
    values = np.linspace(0, 1, 65)
    scale.pcolormesh([0, 1], values, ((values[:-1]+values[1:])/2)[:, None],
                     cmap=cmap, vmin=0, vmax=1, shading="flat", edgecolors="face", linewidth=.25)
    scale.set(xticks=[], yticks=[0, 1], yticklabels=["0%", "100%"])
    scale.yaxis.tick_right()
    scale.tick_params(axis="y", length=0, labelsize=7.8, pad=2)


def draw():
    setup(DEFAULT_FONT)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
                         "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
                         "mathtext.cal": "Times New Roman", "mathtext.fallback": None})
    clip, methods, _, _ = measured_example()
    power = np.mean(clip**2, axis=1)
    selected = next(channels for key, _, channels in methods if key == "envelope_ridge")
    with np.load(RT / "envelope_model.npz") as model:
        sets, features = model["coefficients"].shape
        penalty = model["alpha"].item()
    assert features == len(power) + 1 and len(selected) == 4

    width, height = 480, 88
    fig = plt.figure(figsize=(width/72, height/72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0), aspect="equal")
    ax.set_axis_off()
    middle, right, y = 246, 429, 51.5
    for x, heading in [(64, "Relative microphone power"), (middle, "Ridge Regression"),
                       (right, "Highest-scoring set")]:
        label(ax, x, 9, heading, 10.7, align="center", emphasis=True)

    channels = channel_layout()
    power_map(fig, width, height, power, channels)
    arrow(ax, 112, 153, y)
    label(ax, 132.5, y-8, f"{features} features", 8.8, align="center")

    ax.add_patch(Rectangle((middle-88, 21), 176, 61, fc="#FDE3E2", ec=INK, lw=.8))
    score = rf"$\mathrm{{score}}_k(x)=b_k+\sum_{{j=1}}^{{{features}}}w_{{kj}}x_j$"
    fit = (r"$\min_{w_k,b_k}\;\sum_n (y_{nk}-\mathrm{score}_k(x_n))^2"
           rf"+{penalty:g}\sum_j w_{{kj}}^2$")
    label(ax, middle, 38, score, 12, align="center")
    label(ax, middle-77, 68, "Fit", 9)
    label(ax, middle+9, 68, fit, 9.6, align="center")

    arrow(ax, 340, 393, y)
    label(ax, 366.5, y-8, f"{sets} scores", 8.8, align="center")
    side = 61
    ax.add_patch(Rectangle((right-side/2, y-side/2), side, side, fc="#F5F8FA", ec=INK, lw=.8))
    for (row, col), channel in np.ndenumerate(channels):
        x = right + (col-1.5)*side/4
        cy = y + (row-1.5)*side/4
        picked = channel in selected
        ax.add_patch(Circle((x, cy), 6.3 if picked else 2.9, fc=CORAL if picked else "white",
                            ec=INK if picked else "#9EABB4", lw=.8))
        if picked:
            label(ax, x, cy, str(channel+1), 8.2, align="center", emphasis=True)

    path = OUT / "obs2-ridge-regression-selector"
    fig.savefig(path.with_suffix(".pdf"), metadata={"Title": "Ridge Regression for microphone selection"})
    fig.savefig(path.with_suffix(".png"), dpi=1200)
    plt.close(fig)


if __name__ == "__main__":
    draw()
