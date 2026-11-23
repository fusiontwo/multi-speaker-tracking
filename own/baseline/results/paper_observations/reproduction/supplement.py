"""Controlled spatial extraction and a matched-budget negative control."""

import numpy as np
from graphics import INK, BLUE, GREEN, page, panel, grid, export
from derive import csv


def spatial():
    f = page(3.6)
    a = panel(f, [0.104, 0.33, 0.34, 0.41], "a")
    raw = csv("03_spatial_effectiveness/paired_bearings.csv").query("source==0")
    for _, g in raw.groupby("room"):
        g = g.sort_values("angle")
        a.plot(g.angle, g.gain, color="#aebcbf", lw=0.7, zorder=1)
    g = csv("tables/bearings.csv")
    a.errorbar(
        g.angle,
        g.value,
        yerr=[g.value - g.lo, g.hi - g.value],
        fmt="o-",
        ms=3.5,
        capsize=2,
        color=BLUE,
        lw=1.35,
        label="PATSE · six-room mean",
    )
    a.axhline(0, color=INK, lw=0.6, ls=":")
    a.set(
        xticks=[0, 30, 60, 90, 120, 150, 180],
        xlim=(-5, 185),
        xlabel="Angle between speakers (degrees)",
        ylabel="Target separation gain (SI-SDR, dB)",
    )
    grid(a, "y")
    a.legend(loc="upper left", fontsize=8)
    b = panel(f, [0.65, 0.33, 0.316, 0.41], "b")
    d = csv("tables/phase_probe.csv")
    for j, (feature, col, marker) in enumerate([("PhaseCoder", BLUE, "o"), ("IPD", INK, "s")]):
        for y, cohort in enumerate(["all", "enrolled"]):
            r = d[(d.feature == feature) & (d.cohort == cohort)].iloc[0]
            pos = y + (0.13 if j == 0 else -0.13)
            b.errorbar(
                100 * r.value,
                pos,
                xerr=[[100 * (r.value - r.lo)], [100 * (r.hi - r.value)]],
                fmt=marker,
                color=col,
                mfc="white" if j else col,
                lw=1.25,
                ms=4,
                capsize=2,
                label=feature if y == 0 else None,
            )
    b.set(
        yticks=[0, 1],
        yticklabels=["All targets\n12,778 turns", "Enrolled targets\n9,555 turns"],
        xticks=[0, 25, 50, 75, 100],
        xlim=(0, 100),
        ylim=(-0.50, 1.65),
        xlabel="Correct speaker identifications (%)",
    )
    b.legend(loc="upper left", ncol=2, columnspacing=1, handlelength=1.1, fontsize=8)
    grid(b)
    export(f, "S1_spatial_evidence", "figures_supplementary")


def budgets():
    f = page(3.55)
    a = panel(f, [0.103, 0.33, 0.346, 0.416], "a")
    d = csv("tables/threshold_sensitivity.csv").query("action=='channel4'").sort_values("cut")
    for col, lab, c, m, ls in [
        ("full_only", "Seven mics only", INK, "s", "--"),
        ("subset_only", "Four mics only", BLUE, "o", "-"),
    ]:
        a.plot(d.cut * 100, d[col], ls, color=c, marker=m, ms=4, mfc="white" if m == "s" else c, label=lab)
    a.set(
        xticks=[5, 25, 50, 75, 95],
        xlabel="Required share of a turn covered (%)",
        ylabel="Turns covered by one layout only",
        ylim=(-22, 470),
    )
    a.legend(loc="upper left", fontsize=8)
    grid(a, "y")
    b = panel(f, [0.624, 0.33, 0.336, 0.416], "b")
    v = csv("07_compute_tradeoff/optimizer_recheck.csv")
    for j, (p, lab, c, m) in enumerate(
        [
            ("oracle_fixed_channel7_net_objective", "Seven mics if selected", INK, "s"),
            ("oracle_dynamic_net_objective", "Choose two, four or seven", GREEN, "D"),
        ]
    ):
        g = v[v.policy == p].sort_values("fraction")
        y = g.gain - g.damage
        x = np.array([0, 1]) + [-0.05, 0.05][j]
        b.plot(
            x,
            y,
            linestyle=["--", "-"][j],
            marker=m,
            color=c,
            mfc="white" if j == 0 else c,
            ms=4.5,
            label=lab,
        )
        for xx, yy in zip(x, y):
            b.text(xx, yy + (2.2 if j else -2.3), str(yy), ha="center", va="center", color=c, fontsize=8.2)
    b.set(
        xticks=[0, 1],
        xticklabels=["50%", "100%"],
        xlabel="Available share of measured runtime budget",
        ylabel="Recovered turns minus lost turns",
        xlim=(-0.27, 1.27),
        ylim=(119, 159),
        yticks=[120, 130, 140, 150],
    )
    b.legend(loc="upper left", fontsize=7.9, labelspacing=0.13)
    grid(b, "y")
    export(f, "S2_microphone_budget", "figures_supplementary")


if __name__ == "__main__":
    spatial()
    budgets()
