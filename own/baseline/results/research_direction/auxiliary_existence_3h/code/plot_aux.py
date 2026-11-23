"""Generate all four English-captioned figures from the measured results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve
import numpy as np
import json
from auxlib import FS, MODES, OUT, STEMS, read, save, stable
from stream_io import raw_block, beam_pair
from signals import stft

F = OUT / "figures"
F.mkdir(parents=True, exist_ok=True)
COL = {
    "No Verification": "#576271",
    "Acoustic-only": "#2376a7",
    "Spatial-only": "#c06b27",
    "Acoustic + Spatial": "#087f72",
}
LAB = {"DISTINCT": "#087f72", "LEAKAGE": "#c06b27", "ARTIFACT": "#85649a", "UNVERIFIABLE": "#c7ccd1"}
SHORT = ["Pass all", "Acoustic", "Spatial", "Combined"]
plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "svg.hashsalt": "aux-existence-20261123",
    }
)


def output(fig, name):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(F / (name + "." + ext), dpi=600, bbox_inches="tight")
    p = F / (name + ".svg")
    p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines()) + "\n")
    plt.close(fig)


def bars(ax, data, order):
    x = np.zeros(len(data))
    for lab, c in LAB.items():
        v = np.array([g.get(lab, 0) for g in data])
        ax.barh(
            np.arange(len(v)),
            v,
            left=x,
            height=0.56,
            color=c,
            label=lab.title(),
            edgecolor="white",
            linewidth=0.4,
        )
        x += v
    ax.set_yticks(range(len(data)), order)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce0e3", lw=0.55)


def labels(lab):
    matched = set(pd.read_csv(OUT / "anchors.csv").query("extra_models").candidate)
    sets = [
        lab[(lab.model == m) & lab.candidate.isin(matched)]
        for m in ["directional", "SpatialNet", "MCA-local"]
    ]
    sets += [lab[lab.dataset == "notsofar"]]
    counts = [v.label.value_counts() for v in sets]
    fig, ax = plt.subplots(figsize=(6.6, 2.45), layout="constrained")
    bars(
        ax,
        [v * 100 / v.sum() for v in counts],
        [
            f"{name}  (n={len(s)})"
            for name, s in zip(["Directional", "SpatialNet", "MCA local", "NOTSOFAR directional"], sets)
        ],
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Candidate labels (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), ncol=4, frameon=False)
    pd.DataFrame(counts, index=["Directional", "SpatialNet", "MCA local", "NOTSOFAR"]).reindex(
        columns=list(LAB), fill_value=0
    ).fillna(0).to_csv(F / "01_values.csv")
    output(fig, "01_label_distribution")


def compare(d):
    v = d[
        (d.dataset == "libricss")
        & (d.model == "directional")
        & (d.split == "test")
        & d.purged_keep
        & (d.label != "UNVERIFIABLE")
    ]
    z = (
        pd.read_csv(OUT / "comparison.csv")
        .query("split=='test' and model=='directional' and cohort=='source_purged'")
        .set_index("policy")
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 2.65), layout="constrained")
    rows = []
    for i, m in enumerate(MODES):
        g = v[v.policy == m]
        y = g.label.eq("DISTINCT")
        precision, recall, _ = precision_recall_curve(y, g.score)
        if m == "No Verification":
            a.plot([1], [y.mean()], "s", color=COL[m], label=SHORT[i])
        else:
            a.step(recall, precision, where="post", lw=1.35, color=COL[m], label=SHORT[i])
            vals = [z.at[m, "recall_at_far" + str(k)] for k in [5, 10, 20]]
            b.plot([5, 10, 20], np.array(vals) * 100, "o-", ms=4, color=COL[m], label=SHORT[i])
            count = int(z.at[m, "matched_tp10"])
            total = int(z.at[m, "distinct"])
            offset = {"Acoustic-only": (4, -10), "Spatial-only": (-19, 2), "Acoustic + Spatial": (0, 7)}[
                m
            ]
            b.annotate(
                f"{count}/{total}",
                (10, vals[1] * 100),
                xytext=offset,
                textcoords="offset points",
                fontsize=7,
                color=COL[m],
            )
        rows.extend(dict(policy=m, recall=r, precision=p) for r, p in zip(recall, precision))
    a.set(
        xlabel="Recall",
        ylabel="Precision",
        xlim=(-0.02, 1.02),
        ylim=(max(0, np.floor(20 * (min(row["precision"] for row in rows) - 0.04)) / 20), 1.025),
        title="Certified candidate labels",
    )
    b.set(
        xlabel="False acceptance allowance (permitted errors)",
        ylabel="Distinct-speaker recall (%)",
        xticks=[5, 10, 20],
        xticklabels=[f"{k}% ({int(z.at['Acoustic-only', 'negative'] * k // 100)})" for k in [5, 10, 20]],
        ylim=(-2, 103),
        title="Matched empirical false acceptance",
    )
    for ax in [a, b]:
        ax.grid(color="#dce0e3", lw=0.55)
        ax.set_axisbelow(True)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False)
    pd.DataFrame(rows).to_csv(F / "02_pr_points.csv", index=False)
    output(fig, "02_verifier_comparison")


def acceptances(d):
    a = d[(d.dataset == "libricss") & (d.model == "directional") & (d.split == "test") & d.purged_keep]
    n = d[d.dataset == "notsofar"]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.65), layout="constrained")
    out = []
    for ax, g, name in zip(axes, [a, n], ["LibriCSS test", "NOTSOFAR transfer"]):
        counts = [
            g[(g.policy == m) & (g.decision == "ACCEPT")].label.value_counts().to_dict() for m in MODES
        ]
        bars(ax, counts, SHORT)
        ax.set_xlabel("Accepted candidates (count)")
        ax.set_title(name, loc="left")
        for ix, c in enumerate(counts):
            out.append(dict(cohort=name, policy=MODES[ix], **c))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False)
    pd.DataFrame(out).fillna(0).to_csv(F / "03_values.csv", index=False)
    output(fig, "03_accepted_sources")


def panel(d):
    z = d[
        (d.dataset == "libricss")
        & (d.model == "directional")
        & (d.split == "test")
        & d.purged_keep
        & (d.policy == "Acoustic + Spatial")
    ]
    cases = []
    quiet = pd.read_csv(OUT / "quiet_controls.csv")
    for lab, action in [("DISTINCT", "ACCEPT"), ("LEAKAGE", "ACCEPT"), ("ARTIFACT", "ACCEPT")]:
        v = z[(z.label == lab) & (z.decision == action)]
        if v.empty:
            v = z[z.label == lab]
        off = False
        if v.empty:
            v = quiet[(quiet.label == lab) & (quiet.split == "test")]
            off = True
        if v.empty:
            continue
        row = v.assign(key=v.candidate.map(stable)).sort_values("key").iloc[0]
        cases.append(
            dict(
                session=row.session,
                block=int(row.block),
                label=lab,
                decision="Off gate" if off else row.decision,
                score=None if off else float(row.score),
            )
        )
    recs = read(OUT / "recordings.json")
    maps = {r["session"]: r for r in map(json.loads, STEMS.open())}
    fig, axes = plt.subplots(3, len(cases), squeeze=False, figsize=(7.35, 3.85), layout="constrained")
    for j, item in enumerate(cases):
        sid = item["session"]
        b = item["block"]
        r = recs[sid]
        x = raw_block(r, b)
        y, _ = beam_pair(x)
        zz = abs(stft(y)[:129, :, :100])
        v = 20 * np.log10(np.maximum(zz, 1.0e-8))
        for k, lab in enumerate(["Primary", "Auxiliary"]):
            ax = axes[k, j]
            picture = ax.imshow(
                v[:, k, :],
                origin="lower",
                extent=[0, 1, 0, 4],
                vmin=-90,
                vmax=-20,
                aspect="auto",
                cmap="magma",
                rasterized=True,
            )
            rms = 10 * np.log10(max(float(np.mean(y[:, k] ** 2)), 1.0e-14))
            ax.text(
                0.98,
                0.95,
                f"{rms:.0f} dBFS RMS",
                ha="right",
                va="top",
                transform=ax.transAxes,
                fontsize=6,
                color="white",
                bbox=dict(facecolor="black", alpha=0.5, pad=1.3, edgecolor="none"),
            )
            if j == 0:
                ax.set_ylabel(lab + " (kHz)")
            if k == 0:
                ax.set_title(item["label"].title() + " · " + item["decision"].title(), fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([0, 2, 4])
        from stream_io import slice_audio

        ctx = slice_audio(maps[sid]["audio_path"], b * FS, FS)
        energy = np.sqrt(np.mean(ctx.reshape(25, 640, -1) ** 2, axis=1))
        who = np.argsort(-energy.mean(0))[:2]
        ax = axes[2, j]
        tt = (np.arange(25) + 0.5) / 25
        for i, k in enumerate(who):
            ax.plot(
                tt,
                20 * np.log10(energy[:, k].clip(1.0e-5)),
                color=["#2376a7", "#c06b27"][i],
                lw=1.1,
                label=f"Stem {k}",
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(-100, -4)
        ax.set_xlabel(f"Time in block {b} (s)")
        if j == 0:
            ax.set_ylabel("Playback (dBFS)")
        ax.legend(ncol=2, loc="upper right", fontsize=6, frameon=False)
        ax.grid(color="#dce0e3", lw=0.55)
    fig.colorbar(
        picture, ax=axes[:2, :].ravel().tolist(), shrink=0.8, pad=0.015, label="STFT magnitude (dBFS)"
    )
    save(F / "04_examples.json", cases)
    output(fig, "04_waveform_examples")


if __name__ == "__main__":
    lab = pd.read_csv(OUT / "labels.csv")
    d = pd.read_csv(OUT / "predictions.csv").merge(lab[["id", "label"]], on="id", validate="many_to_one")
    labels(lab)
    compare(d)
    acceptances(d)
    panel(d)
