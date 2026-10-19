#!/usr/bin/env python3
"""Plot proposed channel subsets in the user's photo orientation.

Channel positions come from the supplied numbered photo and miniDSP's 42 mm
pitch, recorded in array_presets.json. This is a layout guide, not an acoustic
simulation or a measured performance ranking. It never controls the device.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    data = json.loads((root / 'array_presets.json').read_text())
    xy = np.array([data['geometry_mm_by_channel'][str(ch)][:2] for ch in range(1, 17)])
    fig, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    for ax, preset in zip(axes.flat, data['presets']):
        active = np.array([ch in preset['channel_ids'] for ch in range(1, 17)])
        for grid in (-63, -21, 21, 63):
            ax.plot([-63, 63], [grid, grid], color='#e1e5eb', zorder=0)
            ax.plot([grid, grid], [-63, 63], color='#e1e5eb', zorder=0)
        ax.scatter(*xy[~active].T, s=420, facecolors='#f2f4f7', edgecolors='#d1d5db')
        ax.scatter(*xy[active].T, s=420, color='#176baf')
        for ch, (x, y) in enumerate(xy, 1):
            ax.text(x, y, str(ch), ha='center', va='center', weight='bold',
                    color='white' if active[ch - 1] else '#9ca3af', fontsize=10)
        points = xy[active]
        diameter = np.linalg.norm(points[:, None] - points[None, :], axis=2).max()
        ids = ', '.join(map(str, preset['channel_ids']))
        if len(ids) > 40:
            ids = ', '.join(map(str, preset['channel_ids'][:8])) + '\n' + ', '.join(map(str, preset['channel_ids'][8:]))
        ax.set_title(preset['title'], weight='bold')
        ax.set_xlabel(f'ON: {ids}\nMaximum baseline: {diameter:.1f} mm', fontsize=9)
        ax.set_xlim(-84, 84)
        ax.set_ylim(-84, 84)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle('UMA-16 channel subsets | same orientation as the numbered photo\n'
                 'Blue = ON, gray = OFF | Adjacent grid spacing: 42 mm | QasHctl Ch. = number - 1', fontsize=14)
    output = root / 'figures'
    output.mkdir(exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'array_presets.{suffix}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
