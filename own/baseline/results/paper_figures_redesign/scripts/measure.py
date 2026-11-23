"""Recount the observation figures from the frozen experiment receipts."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

PACKAGE = Path(__file__).resolve().parents[1]
BASE = PACKAGE.parents[1]
ARCHIVE = BASE / "results/paper_observations"
MET = BASE / "results/metrics"
OLD = BASE / "results/baseline_reanalysis"
SEED = 20261123
MODEL = {
    "Community-1": "Community-1",
    "MCA / NSD": "MCA-DCF-DS (local)",
    "Beyond DER": "Beyond DER (local)",
    "Turn oracle": "Best of both (oracle)",
    "Three-way oracle": "Best of three (oracle)",
}
WAVES = {"mca": "MCA-DCF-DS", "spatialnet": "SpatialNet", "arraydps": "ArrayDPS", "patse": "PATSE"}
BANDS = ["0–1", ">1–25", ">25–75", ">75–100"]


class Measurements:
    def __init__(self, dest):
        self.dest = dest
        self.inputs = {}
        dest.mkdir(parents=True, exist_ok=True)

    def source(self, path):
        path = Path(path)
        if path not in self.inputs:
            with path.open("rb") as f:
                self.inputs[path] = hashlib.file_digest(f, "sha256").hexdigest()
        return path

    def csv(self, path):
        return pd.read_csv(self.source(path))

    def json(self, path):
        return json.loads(self.source(path).read_text())

    def save(self, name, rows):
        pd.DataFrame(rows).to_csv(self.dest / (name + ".csv"), index=False, float_format="%.12g")


def bootstrap_rows(n):
    return np.random.default_rng(SEED).integers(0, n, (2000, n))


def fraction(num, den, draw):
    num, den = np.asarray(num), np.asarray(den)
    boot_num, boot_den = num[draw].sum(axis=1), den[draw].sum(axis=1)
    rep = np.divide(boot_num, boot_den, out=np.full(boot_num.shape, np.nan), where=boot_den != 0)
    return num.sum() / den.sum(), rep


def interval(rep):
    return np.nanquantile(rep, [0.025, 0.975])


def activity_duration(segments, start, end):
    """Seconds at each concurrency level inside the evaluation interval."""
    events = [(start, 0), (end, 0)]
    for seg in segments:
        lo, hi = max(start, seg["start"]), min(end, seg["end"])
        if hi > lo:
            events.extend([(lo, 1), (hi, -1)])
    times, changes = np.array(sorted(events)).T
    levels = np.cumsum(changes)[:-1].astype(int)
    widths = np.diff(times)
    keep = widths > 0
    return np.bincount(levels[keep], weights=widths[keep])


def timing_control(m, sessions, predictions, cov, oracle, meetings, draw):
    """Keep slot duty and concurrency; rotate all local Beyond DER slots by the same amount."""
    from activity import score

    high = oracle.band.eq(BANDS[-1])
    candidates = high & oracle.coverage.lt(0.5)
    real = cov["Beyond DER"].ge(0.5) & candidates
    rows = []
    for sid in meetings:
        ((a, b),) = sessions[sid]["uem"]
        total = b - a
        native = predictions[sid, "Beyond DER"]
        duration_signature = activity_duration(native, a, b)
        eligible = candidates.loc[sid]
        original = real.loc[sid]
        for shift in [0.25, 0.5, 0.75]:
            rotated = []
            for seg in native:
                lo, hi = max(a, seg["start"]), min(b, seg["end"])
                if hi <= lo:
                    continue
                start = ((lo - a) + shift * total) % total
                end = start + (hi - lo)
                rotated.append(dict(speaker=seg["speaker"], start=a + start, end=a + min(end, total)))
                if end > total:
                    rotated.append(dict(speaker=seg["speaker"], start=a, end=a + end - total))
            assert np.allclose(activity_duration(rotated, a, b), duration_signature, rtol=0, atol=1e-6)
            turns, _, _ = score(sessions[sid], rotated, "Beyond DER", "rotated timing control")
            covered = pd.DataFrame(turns).set_index("utterance_id").coverage.ge(0.5)
            assert set(covered.index) == set(eligible.index)
            added = eligible & covered
            rows.append(
                dict(
                    session=sid,
                    rotation=shift,
                    shared_misses=eligible.sum(),
                    real_rescues=original.sum(),
                    rotated_rescues=added.sum(),
                    same_turns=(original & added).sum(),
                )
            )
    ledger = pd.DataFrame(rows)
    m.save("B_timing_control_meetings", ledger)
    avg = ledger.groupby("session").mean().reindex(meetings)
    rates = []
    for column, condition in [("real_rescues", "Recorded timing"), ("rotated_rescues", "Shifted timing")]:
        value, boot = fraction(avg[column], avg.shared_misses, draw)
        lo, hi = 100 * interval(boot)
        rates.append(
            dict(
                condition=condition,
                mean_count=avg[column].sum(),
                shared_misses=avg.shared_misses.sum(),
                pct=100 * value,
                lo=lo,
                hi=hi,
            )
        )
    m.save("B_timing_rates", rates)
    vals, boot = fraction(avg.real_rescues - avg.rotated_rescues, avg.shared_misses, draw)
    lo, hi = 100 * interval(boot)
    m.save(
        "B_timing_control",
        [
            dict(
                shared_misses=avg.shared_misses.sum(),
                real=avg.real_rescues.sum(),
                rotated_mean=avg.rotated_rescues.sum(),
                same_turns_mean=avg.same_turns.sum(),
                aligned_minus_rotated_pp=100 * vals,
                lo=lo,
                hi=hi,
            )
        ],
    )


def diarizers(m, sessions):
    from activity import score

    # This index is used only to locate native prediction files. Re-integrate their intervals.
    index = m.csv(ARCHIVE / "01_failure_landscape/core_der_by_meeting.csv.gz")
    meetings = sorted(index.session.unique())
    pred, mapping, rows = {}, {}, []
    for r in index.itertuples():
        native = m.json(r.file)
        assert m.inputs[Path(r.file)] == r.sha256
        if r.model == "Community-1":
            seg = native["diarization"]["unknown"]
        elif isinstance(native, dict):
            seg = native.get("SC_initialized_NSD", native.get("segments"))
        else:
            seg = native
        turns, _, ids = score(sessions[r.session], seg, r.model, r.file)
        pred[r.session, r.model] = seg
        mapping[r.session, r.model] = ids
        rows.extend(turns)
    d = pd.DataFrame(rows)
    assert (
        len(meetings) == 93
        and d.groupby("utterance_id").size().eq(3).all()
        and d.utterance_id.nunique() == 22117
    )
    d["miss"] = d.coverage.lt(0.5)
    d["band"] = pd.cut(d.overlap, [-0.001, 0.01, 0.25, 0.75, 1.000001], labels=BANDS)
    draw = bootstrap_rows(len(meetings))
    # Select one existing diarizer per complete turn using its reference speaker mapping.
    ids = ["session", "utterance_id"]
    cov = d.pivot(index=ids, columns="model", values="coverage")
    speech = d.pivot(index=ids, columns="model", values="any_coverage")
    pair = ["Community-1", "MCA / NSD"]
    oracle = d.loc[d.model.eq("Community-1")].copy().set_index(ids)
    oracle["coverage"] = cov[pair].max(axis=1)
    oracle["model"] = "Turn oracle"
    oracle["miss"] = oracle.coverage.lt(0.5)

    # A run can register activity yet have insufficient coverage for the target speaker.
    shared = []
    for threshold in [0.25, 0.50, 0.75]:
        v = oracle[["band"]].copy()
        v["both_miss"] = cov[pair].max(axis=1).lt(threshold)
        v["both_miss_speech_present"] = v.both_miss & speech[pair].min(axis=1).ge(threshold)
        v["all_three_miss"] = cov.max(axis=1).lt(threshold)
        v["turns"] = 1
        g = v.groupby(["session", "band"], observed=True).sum().reset_index()
        g["coverage_threshold"] = threshold
        shared.append(g)
    shared = pd.concat(shared, ignore_index=True)
    m.save("B_shared_misses_by_meeting", shared)
    ratios = []
    for (threshold, band), g in shared.groupby(["coverage_threshold", "band"], observed=True):
        v = g.set_index("session")[
            ["both_miss", "both_miss_speech_present", "all_three_miss", "turns"]
        ].reindex(meetings, fill_value=0)
        for key, num, den in [
            ("Both miss", "both_miss", "turns"),
            ("Both detect speech given both miss", "both_miss_speech_present", "both_miss"),
            ("Three-system oracle misses", "all_three_miss", "turns"),
        ]:
            rate, boot = fraction(v[num], v[den], draw)
            lo, hi = 100 * interval(boot)
            ratios.append(
                dict(
                    coverage_threshold=threshold,
                    overlap_band=band,
                    measure=key,
                    numerator=v[num].sum(),
                    denominator=v[den].sum(),
                    pct=100 * rate,
                    lo=lo,
                    hi=hi,
                )
            )
    m.save("B_shared_misses", ratios)
    timing_control(m, sessions, pred, cov, oracle, meetings, draw)
    three = oracle.copy()
    three["model"] = "Three-way oracle"
    three["coverage"] = cov.max(axis=1)
    three["miss"] = three.coverage.lt(0.5)
    d = pd.concat([d, oracle.reset_index(), three.reset_index()], ignore_index=True)
    sums = d.groupby(["model", "session", "band"], observed=True).miss.agg(["sum", "size"]).reset_index()
    m.save("B_meeting_counts", sums)
    rows, changes = [], []
    for model, q in sums.groupby("model"):
        reps = []
        for band in BANDS:
            v = q[q.band == band].set_index("session")[["sum", "size"]].reindex(meetings, fill_value=0)
            value, boot = fraction(v["sum"], v["size"], draw)
            lo, hi = interval(boot)
            rows.append(
                dict(
                    model=MODEL[model],
                    overlap_band=band,
                    misses=v["sum"].sum(),
                    turns=v["size"].sum(),
                    meetings_with_turns=int(v["size"].gt(0).sum()),
                    miss_pct=value * 100,
                    lo=lo * 100,
                    hi=hi * 100,
                )
            )
            reps.append((value, boot))
        lo, hi = interval(100 * (reps[-1][1] - reps[0][1]))
        changes.append(dict(model=MODEL[model], gap_pp=100 * (reps[-1][0] - reps[0][0]), lo=lo, hi=hi))
    m.save("B_overlap", rows)
    m.save("B_high_minus_low", changes)
    q = d.copy()
    sp = q[["session", "model", "speaker", "speaker_seconds"]].drop_duplicates()
    assert not sp.duplicated(["session", "model", "speaker"]).any()
    gr = sp.groupby(["model", "session"]).speaker_seconds
    sp["rank_pct"] = (gr.rank(method="average") - 0.5) / gr.transform("size")
    sp["quartile"] = pd.cut(sp.rank_pct, [0, 0.25, 0.5, 0.75, 1], labels=[1, 2, 3, 4]).astype(int)
    q = q.merge(sp, validate="many_to_one")
    q["length_band"] = pd.cut(q.duration, [0, 1, 2, 5, np.inf]).astype(str)
    group = ["model", "session", "band", "length_band"]
    t = (
        q[q.quartile.isin([1, 4])]
        .groupby(group + ["quartile"], observed=True)
        .miss.agg(["sum", "size"])
        .unstack()
    )
    t = t.dropna().reset_index()
    t.columns = [str(a) + (str(b) if b else "") for a, b in t.columns]
    t["weight"] = t.size1 + t.size4
    t["weighted_gap"] = (t.sum1 / t.size1 - t.sum4 / t.size4) * t.weight
    m.save("C_matched_cells", t)
    quartiles = []
    for model, g in t.groupby("model"):
        for j in [1, 4]:
            by = (
                g.assign(events=g["sum" + str(j)] / g["size" + str(j)] * g.weight)
                .groupby("session")[["events", "weight"]]
                .sum()
                .reindex(meetings, fill_value=0)
            )
            value, boot = fraction(by.events, by.weight, draw)
            lo, hi = 100 * interval(boot)
            quartiles.append(dict(model=MODEL[model], quartile=j, miss_pct=100 * value, lo=lo, hi=hi))
    m.save("C_quartile_rates", quartiles)
    rows = []
    gap_draws = {}
    for model, g in t.groupby("model"):
        by = g.groupby("session")[["weighted_gap", "weight"]].sum().reindex(meetings, fill_value=0)
        value, boot = fraction(by.weighted_gap, by.weight, draw)
        gap_draws[model] = (value, boot)
        lo, hi = interval(boot)
        rows.append(
            dict(
                model=MODEL[model],
                cells=len(g),
                turns=int(by.weight.sum()),
                meetings=len(by),
                gap_pp=100 * value,
                lo=100 * lo,
                hi=100 * hi,
            )
        )
    m.save("C_participation", rows)
    changes = []
    for oracle_id, baseline_id in [
        ("Turn oracle", "Community-1"),
        ("Three-way oracle", "Community-1"),
        ("Three-way oracle", "Turn oracle"),
    ]:
        value, boot = gap_draws[oracle_id]
        base, base_draw = gap_draws[baseline_id]
        lo, hi = 100 * interval(boot - base_draw)
        changes.append(
            dict(
                model=MODEL[oracle_id],
                reference=MODEL[baseline_id],
                gap_change_pp=100 * (value - base),
                lo=lo,
                hi=hi,
            )
        )
    m.save("C_oracle_change", changes)
    return pred, mapping


def waveform_turns(m, sessions, pred, mapping):
    from experiments.reanalysis.recovery import references, records
    from shared_cohort import merged, amount
    from experiments.reanalysis.attribution import global_assignment
    from meeteval.wer.wer.cp import cp_word_error_rate

    receipt = m.json(ARCHIVE / "05_model_complementarity/shared_inference.json")
    geom = m.json(MET / "phasecoder_probe_all_test/geometry.json")
    assert (
        receipt["degrees"] == [0, 180]
        and receipt["subset"] == [1, 2, 4, 5]
        and geom["doa_ground_truth"] is None
    )
    rows = []
    for probe in receipt["rows"]:
        case, sid = probe["case"], probe["session"]
        c = m.json(OLD / "matched" / f"{case:02}_spatial.json")
        mca = m.json(OLD / "matched" / f"{case:02}_mca.json")
        array = m.json(MET / f"independent_audit/arraydps/meetings/case_{case:02}/score.json")
        assert probe["pcm_sha256"] == c["input_pcm_sha256"] == mca["input_pcm_sha256"]
        assert c["ref"] == mca["ref"] == array["ref"] and array["count"] == 2
        assert all(
            c[k] == mca[k] == array[k] for k in ("case", "session", "recording", "start", "duration")
        )
        phase = pd.DataFrame(probe["phase"]).pivot(
            index="start_sample", columns="profile", values="azimuth_bin"
        )
        assert (
            list(phase.index) == list(range(0, 64000, 4000)) and phase[["raw", "peak"]].notna().all().all()
        )
        s = sessions[sid]
        ref = references(s, c)
        sources = {
            "raw": c["actions"]["raw"],
            "spatialnet": c["actions"]["spatialnet"],
            "mca": mca["actions"]["mca"],
            "arraydps": array["scores"]["oracle"],
            "patse": probe["patse"],
        }
        outcomes = {}
        for name, score in sources.items():
            independent = cp_word_error_rate(c["ref"], score["hyp"])
            assert (
                independent.errors == score["score"]["errors"]
                and independent.length == score["score"]["length"]
            )
            outcomes[name] = {
                r["utterance_id"]: r for r in records(c, ref, name, score) if r["utterance_id"] is not None
            }
        u_by_id = {u["utterance_id"]: u for u in s["utterances"]}
        start = round(c["start"] * 16000) / 16000
        native = m.json(OLD / "native_activity" / f"{sid}.json")
        assert native["session"] == sid and native["model"] == mca["model"]
        assert [
            v for v in native["segments"] if v["start"] < start + c["duration"] and v["end"] > start
        ] == mca["estimated_activities"]
        native_mapping = global_assignment(s, native["segments"])[0]
        for uid, raw in outcomes["raw"].items():
            u = u_by_id[uid]
            sp = str(u["speaker"])
            a = max(start, u["start"])
            b = min(start + c["duration"], u["end"])
            assert b > a and any(lo <= a <= b <= hi for lo, hi in s["uem"])
            others = merged(
                (v["start"], v["end"])
                for v in s["utterances"]
                if str(v["speaker"]) != sp and v["start"] < b and v["end"] > a
            )
            item = dict(
                case=case,
                session=sid,
                uid=uid,
                speaker=sp,
                words=raw["words"],
                partial_clip=(u["start"] < start or u["end"] > start + c["duration"]),
                overlap=amount(others, a, b) / (b - a),
            )
            for name, scores in outcomes.items():
                item[name] = scores[uid]["edits"]
            for key, name in [("mca_track", "MCA / NSD"), ("beyond", "Beyond DER")]:
                if key == "mca_track":
                    segments, slots = native["segments"], native_mapping
                else:
                    segments, slots = pred[sid, name], mapping[sid, name]
                slot = slots.get(sp)
                iv = merged(
                    (v["start"], v["end"])
                    for v in segments
                    if str(v["speaker"]) == slot and v["start"] < b and v["end"] > a
                )
                item[key] = amount(iv, a, b) / (b - a)
                if key == "mca_track":
                    local = merged(
                        (v["start"], v["end"])
                        for v in mca["estimated_activities"]
                        if str(v["speaker"]) == slot and v["start"] < b and v["end"] > a
                    )
                    assert abs(amount(local, a, b) - amount(iv, a, b)) < 1e-6
                    item["same_slot"] = slot is not None and str(outcomes["mca"][uid]["slot"]) == slot
            rows.append(item)
    d = pd.DataFrame(rows)
    saved = (
        m.csv(ARCHIVE / "05_model_complementarity/shared_turns.csv.gz").set_index("utterance_id").loc[d.uid]
    )
    d["archived_mca_coverage"] = saved.mca_track.to_numpy()
    for k in ["raw", *WAVES, "beyond", "overlap"]:
        assert np.allclose(d[k], saved[k], atol=1e-8)
    assert len(d) == 61 and d.session.nunique() == 18 and d.words.sum() == 259
    m.save("AE_paired_turns", d)
    high = d[d.overlap.ge(0.5 - 1e-8)]
    assert len(high) == 32 and high.session.nunique() == 16
    # A lexical oracle can keep any exact transcript across four front ends on the same turn.
    complementarity = []
    for label, q in [("At least 50%", high), ("Below 50%", d.loc[~d.index.isin(high.index)]), ("All", d)]:
        exact = q[list(WAVES)].eq(0).any(axis=1)
        tracked = q.mca_track.ge(0.5 - 1e-8) | q.beyond.ge(0.5 - 1e-8)
        complementarity.append(
            dict(
                overlap=label,
                turns=len(q),
                meetings=q.session.nunique(),
                mca_exact=q.mca.eq(0).sum(),
                any_four_exact=exact.sum(),
                extra_beyond_mca=(exact & q.mca.gt(0)).sum(),
                either_track=tracked.sum(),
                tracked_without_any_exact=(tracked & ~exact).sum(),
                any_exact_and_either_track=(exact & tracked).sum(),
            )
        )
    m.save("A_output_union", complementarity)
    conditions = {
        "spatialnet": "Blind separation",
        "mca": "Local MC branch",
        "patse": "Fixed 0° and 180° queries",
        "arraydps": "Oracle speaker count (2)",
        "beyond": "Local diarizer",
        "phase": "Azimuth head",
    }
    cells = []
    for k in ["spatialnet", "arraydps", "patse", "beyond", "phase", "mca"]:
        cells.append(
            dict(
                model=WAVES.get(k, {"phase": "PhaseCoder", "beyond": "Beyond DER"}.get(k)),
                condition=conditions[k],
                exact_words=int(high[k].eq(0).sum()) if k in WAVES else "N/A",
                mapped_activity=int(high[{"mca": "mca_track", "beyond": "beyond"}[k]].ge(0.5 - 1e-8).sum())
                if k in ("mca", "beyond")
                else "N/A",
                linked_words=int((high.mca.eq(0) & high.mca_track.ge(0.5 - 1e-8) & high.same_slot).sum())
                if k == "mca"
                else "N/A",
                azimuth_accuracy="Unverified" if k == "phase" else "N/A",
                denominator=len(high),
            )
        )
    m.save("A_evidence", cells)
    rows = []
    for k in WAVES:
        gained = d.raw.gt(0) & d[k].eq(0)
        lost = d.raw.eq(0) & d[k].gt(0)
        v = d.assign(gained=gained, lost=lost).groupby("session")[["gained", "lost"]].sum().to_numpy()
        summ = v[bootstrap_rows(len(v))].sum(axis=1)
        gl, gh = interval(summ[:, 0])
        ll, lh = interval(summ[:, 1])
        rows.append(
            dict(
                model=WAVES[k],
                gained=int(gained.sum()),
                lost=int(lost.sum()),
                net=int(gained.sum() - lost.sum()),
                gain_lo=gl,
                gain_hi=gh,
                loss_lo=ll,
                loss_hi=lh,
                meetings=len(v),
                turns=len(d),
                baseline_wrong=int(d.raw.gt(0).sum()),
                baseline_exact=int(d.raw.eq(0).sum()),
            )
        )
    m.save("E_replacements", rows)


def geometry(m):
    d = m.csv(ARCHIVE / "03_spatial_effectiveness/paired_bearings.csv").query("source==0").copy()
    assert not d.duplicated(["room", "angle"]).any()
    d["gain_db"] = d.si_sdr - d.raw
    assert np.allclose(d.gain, d.gain_db)
    table = d.pivot(index="room", columns="angle", values="gain_db")
    assert table.shape == (6, 8) and table.notna().all().all()
    plan = m.json(OLD / "bearing_plan.json")
    assert len(plan["scenes"]) == 6 and plan["SIR_dB"] == 0 and plan["SNR_dB"] == 15
    draw = bootstrap_rows(len(table))
    boot = table.to_numpy()[draw].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    m.save("D_room_gains", d[["room", "angle", "raw", "si_sdr", "gain_db", "rir_hash"]])
    m.save(
        "D_geometry", pd.DataFrame(dict(angle=table.columns, gain=table.mean().to_numpy(), lo=lo, hi=hi))
    )
    diff = table[120] - table[15]
    l, h = interval(diff.to_numpy()[draw].mean(axis=1))
    m.save("D_paired_difference", [dict(rooms=len(table), mean_db=diff.mean(), lo=l, hi=h)])


def oracle(m):
    d = m.csv(ARCHIVE / "06_recoverability/target_probe.csv.gz")
    continuous = m.csv(ARCHIVE / "01_failure_landscape/estimated_path_words.csv.gz")
    continuous["exact"] = [
        a.split() == b.split() for a, b in zip(continuous.reference, continuous.hypothesis.fillna(""))
    ]
    assert continuous.exact.eq(continuous.edits.eq(0)).all()
    turns = continuous.pivot(index=["session", "utterance_id"], columns="stage_word", values="exact")
    by_meeting = turns.assign(
        gained=~turns.raw & turns.separated, lost=turns.raw & ~turns.separated
    ).groupby("session")
    m.save(
        "E_continuous_check",
        by_meeting.agg(turns=("raw", "size"), gained=("gained", "sum"), lost=("lost", "sum")).reset_index(),
    )
    # Keep the raw-error denominator for recovery and the raw-exact denominator for damage.
    activity = continuous.loc[continuous.stage_word.eq("raw")].set_index(["session", "utterance_id"])
    separated_activity = continuous.loc[continuous.stage_word.eq("separated")].set_index(
        ["session", "utterance_id"]
    )
    assert (
        activity[["coverage", "adequate", "slot"]]
        .sort_index()
        .equals(separated_activity[["coverage", "adequate", "slot"]].sort_index())
    )
    targets = turns.join(activity[["coverage"]], validate="one_to_one")
    meetings = sorted(targets.index.get_level_values("session").unique())
    draw = bootstrap_rows(len(meetings))
    strata = []
    transitions = []
    differences = []
    for threshold in [0.25, 0.5, 0.75]:
        by = targets.assign(
            tracked=targets.coverage.ge(threshold),
            turns=1,
            wrong=~targets.raw,
            correct=targets.raw,
            gained=~targets.raw & targets.separated,
            lost=targets.raw & ~targets.separated,
        )
        g = (
            by.groupby(["session", "tracked"])[["turns", "wrong", "correct", "gained", "lost"]]
            .sum()
            .reset_index()
        )
        g["coverage_threshold"] = threshold
        strata.append(g)
        rates = {}
        for tracked, q in g.groupby("tracked"):
            v = q.set_index("session").reindex(meetings, fill_value=0)
            for num, den in [("gained", "wrong"), ("lost", "correct")]:
                rate, boot = fraction(v[num], v[den], draw)
                lo, hi = 100 * interval(boot)
                transitions.append(
                    dict(
                        coverage_threshold=threshold,
                        tracked=tracked,
                        transition=num,
                        numerator=v[num].sum(),
                        denominator=v[den].sum(),
                        pct=100 * rate,
                        lo=lo,
                        hi=hi,
                    )
                )
                if num == "gained":
                    rates[tracked] = (rate, boot)
        lo, hi = 100 * interval(rates[True][1] - rates[False][1])
        differences.append(
            dict(
                coverage_threshold=threshold, gap_pp=100 * (rates[True][0] - rates[False][0]), lo=lo, hi=hi
            )
        )
    m.save("E_outcomes_by_meeting", pd.concat(strata))
    m.save("E_recovery_by_track", transitions)
    m.save("E_track_gap", differences)
    current = continuous.query("stage_word=='separated' and adequate==False").copy()
    current["priority"] = current.utterance_id.map(
        lambda s: hashlib.sha256(f"{SEED}/{s}".encode()).hexdigest()
    )
    selected = current.sort_values("priority").groupby("session").head(8)
    d = d[~d.adequate].copy()
    assert (
        set(d.utterance_id) == set(selected.utterance_id) and d.groupby("utterance_id").size().eq(6).all()
    )
    d["exact"] = [
        Levenshtein.distance(a.split(), b.split()) == 0
        for a, b in zip(d.reference, d.hypothesis.fillna(""))
    ]
    assert d.exact.eq(d.edits.eq(0)).all()
    t = d.pivot(index=["session", "utterance_id"], columns="action", values="exact")
    slots = [v for v in t.columns if v not in ["raw", "wearable"]]
    assert len(slots) == 4
    q = selected.set_index(["session", "utterance_id"]).loc[t.index]
    cur = q.edits.eq(0)
    f = pd.DataFrame(
        {
            "Estimated path": cur,
            "+ Timed mic 0": cur | t.raw,
            "+ Any MCA slot": cur | t.raw | t[slots].any(axis=1),
            "+ Target wearable": cur | t.raw | t[slots].any(axis=1) | t.wearable,
        }
    )
    m.save("F_sampled_turns", f.reset_index())
    rows = []
    for k in f:
        v = f[k].groupby("session").sum().to_numpy()
        lo, hi = interval(v[bootstrap_rows(len(v))].sum(axis=1))
        rows.append(dict(condition=k, exact=int(v.sum()), turns=len(f), meetings=len(v), lo=lo, hi=hi))
    m.save("F_oracle", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PACKAGE)
    dest = parser.parse_args().output.resolve()
    m = Measurements(dest / "data")
    sys.path[:0] = [str(ARCHIVE / "reproduction"), str(BASE)]
    # The archived scoring utilities create output folders on import. Isolate those side effects.
    with TemporaryDirectory() as temp:
        os.environ["PAPER_OBS_OUT"] = temp
        manifest = m.source(BASE / "results/manifests_20261122/sessions.jsonl")
        sessions = {
            s["session"]: s
            for s in map(json.loads, manifest.read_text().splitlines())
            if s["dataset"] == "notsofar"
        }
        pred, mapping = diarizers(m, sessions)
        waveform_turns(m, sessions, pred, mapping)
    geometry(m)
    oracle(m)
    m.save(
        "input_hashes",
        [dict(path=os.path.relpath(path, BASE), sha256=sha) for path, sha in sorted(m.inputs.items())],
    )


if __name__ == "__main__":
    main()
