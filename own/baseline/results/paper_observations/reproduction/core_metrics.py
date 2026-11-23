"""Common-boundary scoring for the paper's six-baseline, four-task comparison."""

from pathlib import Path

import numpy as np
import pandas as pd

from common import MAN, MET, lines, ratio, read, save, sha
from derive import csv
from evaluation.metrics import diarization
from graphics import INK, BLUE, GREEN, RUST, page, export


def cpwer():
    turns = csv("05_model_complementarity/matched_turns.csv.gz")
    added = (
        csv("05_model_complementarity/unassigned_insertions.csv")
        .groupby(["dataset", "case", "action"])
        .I.sum()
    )
    data = (
        turns.groupby(["dataset", "case", "action", "group"])
        .agg(edits=("edits", "sum"), words=("words", "sum"))
        .reset_index()
    )
    data = data.join(added.rename("unassigned"), on=["dataset", "case", "action"])
    data["unassigned"] = data.unassigned.fillna(0)
    data["total"] = data.edits + data.unassigned
    rows = []
    for (ds, model), g in data.groupby(["dataset", "action"]):
        if model == "channel1":
            continue
        assert len(g) == 18
        rows.append(
            dict(
                dataset=ds,
                model=model,
                edits=int(g.total.sum()),
                words=int(g.words.sum()),
                **ratio(g, "total", "words"),
            )
        )
    result = pd.DataFrame(rows)
    save(result, "tables/core_transcription.csv")
    return result


def der():
    source = csv("00_inventory/diarization_sources.csv")
    sessions = {s["session"]: s for s in lines(MAN) if s["dataset"] == "notsofar"}
    shared = sorted(
        set(source[source.model == "Community-1"].session)
        & set(source[source.model == "MCA / NSD"].session)
    )
    by_session = source.set_index(["session", "model"])
    measures = ["miss_seconds", "false_alarm_seconds", "confusion_seconds"]
    records = []
    for sid in shared:
        session = sessions[sid]
        for model in ["Community-1", "MCA / NSD", "Beyond DER"]:
            if model == "Beyond DER":
                file = MET / "baseline_qualification/beyond_der/test" / sid / "prediction.json"
                native = read(file)
                assert np.isclose(native["threshold"], 0.25)
                seg = native["segments"]
            else:
                file = Path(by_session.loc[(sid, model), "file"])
                seg = read(file)
                if model == "Community-1":
                    seg = seg["diarization"]["unknown"]
                elif isinstance(seg, dict):
                    seg = seg.get("SC_initialized_NSD", seg.get("segments"))
            scores = diarization(session["utterances"], seg, session["uem"], collar=0, skip_overlap=False)
            records.append(
                dict(
                    session=sid,
                    group=session["leakage_group"],
                    model=model,
                    file=str(file),
                    sha256=sha(file),
                    **{k: scores[k] for k in measures + ["reference_speaker_seconds"]},
                )
            )
    d = pd.DataFrame(records)
    assert (
        len(shared) == 93
        and d.groupby("session").reference_speaker_seconds.agg(lambda x: x.max() - x.min()).lt(1e-7).all()
    )
    d["all_errors"] = d[measures].sum(axis=1)
    save(d, "01_failure_landscape/core_der_by_meeting.csv.gz")
    rows = []
    for model, g in d.groupby("model"):
        for component in measures + ["all_errors"]:
            rows.append(
                dict(
                    model=model,
                    component=component,
                    seconds=g[component].sum(),
                    reference_seconds=g.reference_speaker_seconds.sum(),
                    **ratio(g, component, "reference_speaker_seconds"),
                )
            )
    result = pd.DataFrame(rows)
    save(result, "tables/core_diarization.csv")
    return result


def localization():
    frames = pd.read_csv(MET / "phasecoder_rsl_test/colab_whole/active_frames.csv.gz")
    rows = []
    for (profile, distance), g in frames.groupby(["profile", "source_distance_m"]):
        deg = -180 + 10 * g.azimuth_bin
        hit = (g.azimuth_bin != 37) & (((deg - g.source_azimuth_deg + 180) % 360 - 180).abs() <= 10)
        rows.append(
            dict(
                profile=profile,
                distance_m=distance,
                correct=hit.sum(),
                **ratio(g.assign(hit=hit), "hit", cluster="recording"),
            )
        )
    result = pd.DataFrame(rows)
    save(result, "tables/core_localization.csv")
    return result


def axes(f, left, bottom, letter, label):
    ax = f.add_axes([left, bottom, 0.366, 0.235])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d6dbda", lw=0.45)
    ax.tick_params(axis="x", length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#545a5b")
        spine.set_linewidth(0.5)
    f.text(
        left + 0.183, bottom - 0.096, f"({letter})  {label}", ha="center", va="top", size=9.4, weight="bold"
    )
    return ax


def plot(words, activity, location):
    f = page(5.65)
    a = axes(f, 0.10, 0.68, "a", "Transcription · 18 clips per corpus")
    order = ["raw", "spatialnet", "mca", "arraydps"]
    for j, (ds, name, c, hatch) in enumerate(
        [("libricss", "LibriCSS", INK, "///"), ("notsofar", "NOTSOFAR", BLUE, None)]
    ):
        r = words[words.dataset == ds].set_index("model").loc[order]
        x = np.arange(4) + (j - 0.5) * 0.38
        a.bar(
            x,
            r.value * 100,
            0.35,
            color="white" if hatch else c,
            edgecolor=c,
            hatch=hatch,
            lw=0.8,
            label=name,
        )
    a.set(
        xticks=np.arange(4),
        xticklabels=["Mic 0", "SpatialNet", "MCA-\nDCF-DS", "ArrayDPS"],
        ylabel="Word error (cpWER, %)",
        ylim=(0, 155),
        yticks=[0, 50, 100, 150],
    )
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        fontsize=8.2,
        handlelength=1.25,
        columnspacing=0.7,
    )
    b = axes(f, 0.605, 0.68, "b", "Diarization · 93 NOTSOFAR meetings")
    order = ["Community-1", "MCA / NSD", "Beyond DER"]
    base = np.zeros(3)
    for key, c, name, hatch in [
        ("miss_seconds", BLUE, "Miss", None),
        ("confusion_seconds", GREEN, "Wrong ID", "//"),
        ("false_alarm_seconds", RUST, "False alarm", ".."),
    ]:
        r = activity[activity.component == key].set_index("model").loc[order]
        z = 100 * r.value.to_numpy()
        b.bar(
            np.arange(3), z, 0.55, bottom=base, color=c, edgecolor="white", hatch=hatch, lw=0.55, label=name
        )
        base += z
    for i, val in enumerate(base):
        b.text(i, val + 1.6, f"{val:.1f}", ha="center", fontsize=8.2)
    lim = int(np.ceil((max(base) + 9) / 20) * 20)
    b.set(
        xticks=[0, 1, 2],
        xticklabels=["Community-1\n(reference)", "MCA-DCF-DS\n(local)", "Beyond DER\n(local)"],
        ylabel="Diarization error (DER, %)",
        ylim=(0, lim),
        yticks=np.arange(0, lim + 1, 20),
    )
    b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        fontsize=8.1,
        handlelength=1.05,
        columnspacing=0.55,
    )
    c = axes(f, 0.10, 0.206, "c", "PATSE · six simulated rooms")
    angles = csv("tables/bearings.csv")
    x = np.arange(len(angles))
    c.bar(x, angles.value, 0.64, color=BLUE, edgecolor=INK, lw=0.45)
    c.errorbar(
        x,
        angles.value,
        yerr=[angles.value - angles.lo, angles.hi - angles.value],
        fmt="none",
        color=INK,
        lw=0.8,
        capsize=2,
    )
    c.axhline(0, color=INK, lw=0.7)
    c.set(
        xticks=x,
        xticklabels=angles.angle.astype(str),
        xlabel="Target–interferer angle (°)",
        ylabel="SI-SDR gain (dB)",
        ylim=(-2, 8),
        yticks=[-2, 0, 2, 4, 6, 8],
    )
    d = axes(f, 0.605, 0.206, "d", "PhaseCoder · 80 RSL2019 recordings")
    for j, (profile, name, col, hatch) in enumerate(
        [("raw", "Raw gain", INK, "///"), ("common_peak", "Peak-normalized", BLUE, None)]
    ):
        g = location[location.profile == profile].sort_values("distance_m")
        x = np.arange(len(g)) + (j - 0.5) * 0.37
        d.bar(
            x,
            100 * g.value,
            0.32,
            color="white" if hatch else col,
            edgecolor=col,
            hatch=hatch,
            lw=0.8,
            label=name,
        )
        d.errorbar(
            x,
            100 * g.value,
            yerr=[100 * (g.value - g.lo), 100 * (g.hi - g.value)],
            fmt="none",
            color=INK,
            lw=0.75,
            capsize=1.6,
        )
    d.set(
        xticks=np.arange(len(g)),
        xticklabels=[f"{v:g}" for v in g.distance_m],
        xlabel="Source distance on RSL2019 (m)",
        ylabel="Azimuth within ±10° (%)",
        ylim=(0, 100),
        yticks=[0, 25, 50, 75, 100],
    )
    d.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        fontsize=8.1,
        handlelength=1.15,
        columnspacing=0.65,
    )
    export(f, "01_six_baselines")


if __name__ == "__main__":
    plot(cpwer(), der(), localization())
