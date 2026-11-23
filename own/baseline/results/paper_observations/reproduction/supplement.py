"""Supporting duration/identity, aperture and measured waveform evidence."""

import numpy as np
from matplotlib.ticker import MaxNLocator
from graphics import plt, fig, ci, grid, tag, done, BLUE, TEAL, INK, RED, AMBER, GREY, LIGHT, PURPLE
from derive import csv


def returns():
    f, (a, b, c) = fig(h=2.58, weights=[1.13, 1, 0.94])
    d = csv("02_speaker_coverage/strata.csv")
    levels = ["First", "<5 s", "5–30 s", "≥30 s"]
    for name, col, m, ls in [("Community-1", TEAL, "o", "-"), ("MCA / NSD", BLUE, "s", "--")]:
        h = d[(d.model == name) & (d.factor == "gap_bin")]
        for ax, metric in [(a, "miss"), (b, "id_disagreement")]:
            v = h[h.metric == metric].set_index("level").loc[levels]
            ci(
                ax,
                np.arange(4) + (0.05 if m == "s" else -0.05),
                v,
                color=col,
                marker=m,
                line=ls,
                label="MCA" if m == "s" else "Comm.-1",
            )
            ax.set_xticks(range(4), ["First", "<5", "5–30", "≥30"])
            ax.set_xlabel("Since previous turn (s)")
            grid(ax)
    a.set_ylabel("Missed turns (%)")
    a.legend(loc="lower center", ncol=2, fontsize=6.3)
    a.set_ylim(0, 85)
    b.set_ylabel("Attribution disagreement (%)")
    b.set_ylim(0, 35)
    tag(a, "a", "Return interval")
    tag(b, "b", "Attribution proxy")
    v = csv("02_speaker_coverage/controlled.csv")
    for name, col, m in [("Community-1", TEAL, "o"), ("MCA / NSD", BLUE, "s")]:
        h = v[v.model == name].set_index("contrast").loc[["micro", "macro"]]
        ci(c, [0, 1], h, color=col, marker=m, line="-")
    c.set_xticks([0, 1], ["Time", "Speaker"])
    c.set(xlabel="Averaging weight", ylabel="Speaker-time recall (%)", ylim=(45, 87))
    grid(c)
    tag(c, "c", "Averaging matters")
    done(f, "S1_returns_and_coverage", True)


def resources():
    f, (a, b, c) = fig(h=2.66)
    w = csv("03_spatial_effectiveness/wolf_measured_pairs.csv.gz")
    # Do not count the same SCM measurement 28 times per frame.
    s = (
        w.groupby(["session", "start_sample"])
        .agg(ipd=("IPD_concentration", "median"), scm=("SCM_top_fraction", "first"))
        .groupby("session")
        .median()
    )
    for j, col in enumerate([PURPLE, BLUE]):
        v = s.iloc[:, j].sort_values().to_numpy()
        a.scatter(j + np.linspace(-0.15, 0.15, len(v)), v, s=12, color=col, alpha=0.75)
        a.hlines(np.median(v), j - 0.25, j + 0.25, color=INK, lw=1)
    a.set_xticks([0, 1], ["IPD", "SCM"])
    a.set(xlim=(-0.55, 1.55), ylabel="Concentration (0–1)", ylim=(0, 1))
    grid(a)
    tag(a, "a", "WOLF · 14 games")
    d = csv("00_inventory/mcorec_rosters.csv")
    z = d.groupby(["target_participants", "predicted"]).size().reset_index(name="n")
    b.scatter(
        z.target_participants, z.predicted, s=z.n * 5, alpha=0.72, color=BLUE, edgecolors="white", lw=0.4
    )
    lims = [
        min(d.target_participants.min(), d.predicted.min()) - 0.5,
        max(d.target_participants.max(), d.predicted.max()) + 0.5,
    ]
    b.plot(lims, lims, ls="--", color=GREY, lw=0.8)
    b.set(xlabel="Target roster size", ylabel="Local predicted count", xlim=lims, ylim=lims)
    b.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    grid(b)
    tag(b, "b", "MCoRec · 67 rosters")
    d = csv("tables/array_sources.csv")
    for key, col, m in [(0, TEAL, "o"), (1, BLUE, "s")]:
        v = d[d.source == key]
        c.plot(
            v.scene + (-0.07 if key == 0 else 0.07),
            v.gain,
            ls="none",
            marker=m,
            color=col,
            label=f"Source {key + 1}",
        )
    c.axhline(0, lw=0.7, color=GREY)
    c.set_xticks(range(3), ["1", "2", "3"])
    c.set(xlabel="Simulated scene", ylabel="SI-SDR gain (dB)", ylim=(-1, 18))
    c.legend(fontsize=6.5)
    grid(c)
    tag(c, "c", "ArrayDPS · given K = 2")
    done(f, "S2_resource_boundaries", True)


def cases():
    ex = csv("08_case_studies/examples.csv")
    sp = csv("08_case_studies/spectra.csv.gz")
    interval = csv("08_case_studies/intervals.csv")
    f = plt.figure(figsize=(7.1, 4.25), layout="constrained")
    gs = f.add_gridspec(5, 2, height_ratios=[1, 1, 1, 0.85, 0.45], wspace=0.09, hspace=0.05)
    for j, r in enumerate(ex.itertuples()):
        v = sp[sp.case == r.reason]
        start = r.start_frame / 16000
        end = r.end_frame / 16000
        for i, sig in enumerate(["Raw center", "Selected output", "Target wearable"]):
            a = f.add_subplot(gs[i, j])
            z = v[v.signal == sig]
            y = z.filter(regex="^power_").to_numpy().T
            # Floor 50 dB below each signal's 98th percentile; levels are not compared across microphones.
            top = np.percentile(y, 98)
            times = z.second.to_numpy()
            a.pcolormesh(
                np.r_[times - 0.005, times[-1] + 0.005],
                np.arange(29) * 0.25 + 0.03125,
                y,
                vmin=top - 50,
                vmax=top,
                cmap="cividis",
                shading="flat",
            )
            a.set_yticks([1, 6], ["1", "6"])
            a.set_xticks([])
            a.set_xlim(start, end)
            a.set_ylabel("kHz" if j == 0 else "")
            for t in [r.start, r.end]:
                a.axvline(t, lw=0.7, color="white", ls="--")
            a.text(
                0.015,
                0.92,
                sig,
                transform=a.transAxes,
                ha="left",
                va="top",
                fontsize=6.8,
                color="white",
                bbox=dict(facecolor=INK, alpha=0.85, edgecolor="none", pad=1.5),
            )
            if i == 0:
                tag(a, "ab"[j], r.reason + " · " + r.session.replace("MTG_", ""))
        a = f.add_subplot(gs[3, j])
        ints = interval[interval.reason == r.reason]
        target = str(r.source_speaker)
        mapped = str(r.mapped)
        slot = str(r.shown_slot)
        roles = (
            [("GT target", "GT", target, TEAL), ("GT other", "GT", str(r.waveform_match), AMBER)]
            if j == 0
            else [("GT target", "GT", target, TEAL)]
        )
        roles += [("ID " + mapped, "Estimate", mapped, BLUE)]
        if slot != mapped:
            roles += [("ID " + slot, "Estimate", slot, PURPLE)]
        for n, (_, lab, k, col) in enumerate(roles):
            for ev in ints[(ints.layer == lab) & (ints.identity.astype(str) == k)].itertuples():
                a.barh(n, ev.end - ev.start, left=ev.start, height=0.6, color=col)
        a.set_yticks(range(len(roles)), [k[0] for k in roles])
        a.invert_yaxis()
        a.set_xlim(start, end)
        a.set_xlabel("Meeting time (s)")
        a.xaxis.set_major_locator(MaxNLocator(nbins=4))
        a.ticklabel_format(axis="x", useOffset=False)
        a.tick_params(axis="y", length=0)
        a = f.add_subplot(gs[4, j])
        a.axis("off")
        txt = (
            "Target: “yeah”   •   Decoded on target ID: ∅"
            if j == 0
            else "Reference / raw: “… the talents”\nSeparated: “… the talent”"
        )
        a.text(
            0,
            0.52,
            txt + "\n" + f"Wearable match r = {r.correlation:.2f}, lag {r.lag_ms:+.1f} ms",
            transform=a.transAxes,
            va="center",
            fontsize=7.3,
        )
    done(f, "S3_time_aligned_cases", True)


def budget():
    f, (a, b, c) = fig(h=2.79, weights=[1.12, 1, 1])
    v = csv("07_compute_tradeoff/channel_policies.csv")
    variants = [
        "chronological_channel2",
        "random",
        "chronological_channel4",
        "chronological_channel7",
        "low_margin_channel7",
        "oracle_fixed_channel7",
        "oracle_dynamic",
    ]
    labels = ["Fixed 2", "Random", "Fixed 4", "Fixed 7", "Low margin", "Oracle 7", "Oracle 2/4/7"]
    for j, name in enumerate(variants):
        g = v[(v.policy == name) & (v.fraction == 0.5)]
        a.plot([max(0.5, g.damage.mean()), max(0.5, g.gain.mean())], [j, j], color=LIGHT, lw=1.4)
        a.scatter(
            max(0.5, g.damage.mean()), j, s=16, color=RED, marker="x", label="Damage" if not j else None
        )
        a.scatter(
            max(0.5, g.gain.mean()),
            j,
            s=18,
            facecolors="none",
            edgecolors=TEAL,
            marker="o",
            label="Gain" if not j else None,
        )
    a.set_xscale("log")
    a.set_xticks([0.5, 1, 10, 100, 1000], ["0", "1", "10", "100", "1000"])
    a.set_yticks(range(len(labels)), labels)
    a.invert_yaxis()
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    a.set_xlabel("Turn count (log scale above 1)")
    tag(a, "a", "Half-budget actions")
    v = csv("07_compute_tradeoff/model_policy_replay.csv.gz")
    for ax, ds, l in [(b, "libricss", "b"), (c, "notsofar", "c")]:
        for name, col, m, ls in [
            ("mca", TEAL, "o", "-"),
            ("confidence", PURPLE, "^", "--"),
            ("quality", GREY, "x", ":"),
            ("oracle dynamic", AMBER, "s", "-."),
        ]:
            g = v[(v.dataset == ds) & (v.policy == name)].sort_values("fraction")
            ax.plot(
                g.fraction * 100,
                g.net,
                color=col,
                ls=ls,
                marker=m,
                ms=3,
                label={
                    "mca": "Fixed MCA",
                    "confidence": "Confidence",
                    "quality": "Ch. quality",
                    "oracle dynamic": "Oracle",
                }[name],
            )
        ax.set_xticks([0, 50, 100])
        ax.set(xlabel="Additional budget (%)", ylabel="Net exact turns", ylim=(-2, 18))
        grid(ax)
        tag(ax, l, "LibriCSS crops" if ds == "libricss" else "NOTSOFAR crops")
    c.legend(loc="upper left", fontsize=6.4)
    done(f, "S4_policy_cost_and_harm", True)


if __name__ == "__main__":
    returns()
    resources()
    cases()
    budget()
