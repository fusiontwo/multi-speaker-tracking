"""Publication estimates with whole-meeting or dry-pair resampling and support accounting."""

import itertools
import json
import numpy as np
import pandas as pd
from language import CONDITIONS, RESULTS, rows
from manifest import FS

N_BOOT = 5000
VOICE = ["ecapa", "resnet293", "wavlm", "eres2netv2"]
LLM = ["qwen30b", "qwen35b", "tuned4b"]
SPATIAL = ["SRP-PHAT", "Neural-SRP", "Neural-SRP + head", "PhaseCoder + head"]
PLOT = RESULTS / "estimates.csv"


def frame(path):
    return pd.read_json(path, lines=True, convert_dates=False, dtype=False)


def estimate(d, value, cluster, den=None):
    """Ratio of sums. Keep every trial of each sampled cluster together."""
    num = np.asarray(value, float)
    den = np.ones(len(d)) if den is None else np.asarray(den, float)
    data = pd.DataFrame({"cluster": d[cluster].to_numpy(), "numer": num, "denom": den})
    if data.cluster.isna().any():
        raise ValueError(f"Missing {cluster} identifier for bootstrap resampling")
    g = data.groupby("cluster")[["numer", "denom"]].sum()
    support = int((g.denom > 0).sum())
    n = den.sum()
    out = dict(
        value=num.sum() / n if n else None, lo=None, hi=None, n=int(n), clusters=support, valid_draws=0
    )
    if support >= 2:
        rng = np.random.default_rng(421)
        w = rng.multinomial(len(g), np.ones(len(g)) / len(g), size=N_BOOT)
        denom = w @ g.denom.to_numpy()
        valid = denom > 0
        boot = (w @ g.numer.to_numpy())[valid] / denom[valid]
        out.update(zip(("lo", "hi"), np.percentile(boot, [2.5, 97.5])))
        out["valid_draws"] = int(valid.sum())
    return out


def recovery_by_duration(target, sets, best):
    overlap = target[~target.single].copy()
    overlap["seconds"] = (overlap.hi - overlap.lo) / FS
    cutoff = float(overlap.loc[overlap.role == "dev", "seconds"].median())
    test = overlap[overlap.role == "test"].set_index("uid")
    matrix = sets[sets.model.isin(best.values())].pivot(index="uid", columns="model", values="correct")
    out = []
    for label, g in test.groupby(
        np.where(test.seconds <= cutoff, "at_or_below_dev_median", "above_dev_median")
    ):
        for a, b in itertools.permutations(best, 2):
            fail = ~matrix.loc[g.index, best[a]]
            hit = fail & matrix.loc[g.index, best[b]]
            out.append(
                dict(
                    duration_group=label,
                    cutoff_seconds=cutoff,
                    failed=a,
                    recovered_by=b,
                    trials=len(g),
                    recovered=int(hit.sum()),
                    **estimate(g, 100 * hit, "meeting", fail),
                )
            )
    pd.DataFrame(out).to_csv(RESULTS / "recovery-by-duration.csv", index=False)


def both_localized(results):
    pair_lookup = {r["pair"]: r for r in rows("pairs")}
    found = []
    for r in results.itertuples():
        p = pair_lookup[r.pair]
        true = np.array([p["ref_deg"], p["ref_deg"] + p["sign"] * r.angle])
        predicted = np.array(r.directions)
        if len(predicted) < 2:
            found.append(False)
            continue
        distance = np.abs((predicted[:, None] - true[None, :] + 180) % 360 - 180)
        found.append(min(max(distance[0, 0], distance[1, 1]), max(distance[0, 1], distance[1, 0])) <= 20)
    return np.asarray(found)


def collect():
    target = pd.DataFrame(rows("targets")).merge(
        pd.DataFrame(rows("scoring_key")), on="uid", validate="one_to_one"
    )
    target = target[target.role.isin(["dev", "test"])].copy()
    target["single"] = target.active.map(len) == 1
    target["bin"] = target.collision.clip(upper=3)
    ref = target[["uid", "speaker", "active", "single", "bin"]]
    estimates = []

    def add(panel, d, x, series, values, cluster, den=None, **fields):
        estimates.append(
            dict(panel=panel, x=x, series=series, **fields, **estimate(d, values, cluster, den))
        )

    lang = pd.concat(
        frame(RESULTS / f"language-{m}-ref-oracle.jsonl") for m in [*LLM, "previous", "turn_prior"]
    ).merge(ref, on="uid", validate="many_to_one")
    assert len(lang) == len(target) * 4 * 5
    lang["error"] = lang.pred != lang.speaker
    leaders = lang[(lang.role == "dev") & (lang.condition == "ordered10") & lang.model.isin(LLM)]
    text_main = leaders.groupby("model").error.mean().idxmin()
    ordered = lang[(lang.role == "test") & (lang.condition == "ordered10")]
    paired = ordered.pivot(index=["uid", "meeting", "bin"], columns="model", values="error").reset_index()
    for b, g in paired.groupby("bin"):
        for strengthened in ("qwen35b", "tuned4b"):
            gain = g.qwen30b.astype(int) - g[strengthened].astype(int)
            add("1a_paired_gain", g, b, strengthened, 100 * gain, "meeting")
    for m in LLM:
        d = lang[(lang.role == "test") & (lang.model == m) & (lang.condition == "ordered10")]
        for b in (1, 2, 3):
            g = d[d.bin == b]
            add("1a", g, b, m, 100 * g.error, "meeting")
    d = lang[(lang.role == "test") & (lang.model == text_main)]
    pivot = d.pivot(index=["uid", "meeting", "bin"], columns="condition", values="error").reset_index()
    for shared, sn in [(False, "Unique"), (True, "Shared")]:
        g = pivot[(pivot.bin > 1) == shared]
        for c in CONDITIONS:
            add("1b", g, c, sn, 100 * (g.current.astype(int) - g[c].astype(int)), "meeting")
    for first, second in [("shuffled10", "ordered10"), ("ordered10", "ordered20")]:
        add(
            "1b_context_contrast", pivot, second, first,
            100 * (pivot[first].astype(int) - pivot[second].astype(int)), "meeting",
        )
    # Input-equivalence bound only when the entire current-only prompt is identical.
    current = lang[(lang.role == "test") & (lang.model == text_main) & (lang.condition == "current")]
    eq = (
        current.groupby(["meeting", "prompt_sha256"])
        .speaker.value_counts()
        .groupby(level=[0, 1])
        .agg(["sum", "max"])
    )
    eq["unavoidable"] = eq["sum"] - eq["max"]
    eq.to_csv(RESULTS / "language-identical-inputs.csv")
    comparisons = []
    for (model, c, split), g in lang.groupby(["model", "condition", "role"]):
        for label, part in [
            ("all_transcripts", g),
            ("single", g[g.single]),
            ("overlap_source_transcript", g[~g.single]),
        ]:
            comparisons.append(
                dict(
                    model=model,
                    condition=c,
                    split=split,
                    annotation=label,
                    **estimate(part, 100 * part.error, "meeting"),
                )
            )
    pd.DataFrame(comparisons).to_csv(RESULTS / "language-metrics.csv", index=False)
    spatial = pd.concat(
        frame(RESULTS / f"spatial-{n}.jsonl") for n in ["neural", "neural-adapted", "phase", "classical"]
    )
    ss = spatial[spatial.split == "test"]
    for (m, a, s), g in ss.groupby(["model", "angle", "sir"]):
        for col in ("weak", "strong", "exact", "false_positives"):
            add(
                "2-grid",
                g,
                a,
                m,
                g[col] * (1 if col == "false_positives" else 100),
                "pair",
                sir=s,
                metric=col,
            )
    for m in ["Neural-SRP + head", "PhaseCoder + head"]:
        g = ss[(ss.model == m) & (ss.sir == 0)].copy()
        g["localization_failure"] = ~both_localized(g)
        for a, b in zip([0, 0.4, 0.6, 0.8, 0.9], [0.4, 0.6, 0.8, 0.9, 1.01]):
            part = g[(g.rho >= a) & (g.rho < b)]
            add("2c", part, f"{a:.1f}–{min(b, 1):.1f}", m, 100 * part.localization_failure, "pair")
    ac = pd.concat(frame(RESULTS / f"acoustic-{m}-meeting.jsonl") for m in VOICE).merge(ref, on="uid")
    ac["error"] = ac.pred != ac.speaker
    crops = (
        ac[ac.kind == "crop"]
        .groupby(["split", "model", "duration", "meeting", "uid"], as_index=False)
        .error.mean()
    )
    for (split, m, sec), g in crops.groupby(["split", "model", "duration"]):
        add("3a", g, sec, m, 100 * g.error, "meeting", split=split)
    acoustic_main = sorted(
        VOICE,
        key=lambda m: (
            ac[(ac.model == m) & (ac.split == "dev") & (ac.kind == "meeting") & ac.single].error.mean(),
            crops[(crops.model == m) & (crops.split == "dev")].error.mean(),
            m,
        ),
    )[0]
    mix = pd.concat(frame(RESULTS / f"acoustic-{m}-interference.jsonl") for m in VOICE)
    for (split, m, sec, sir), g in mix.groupby(["split", "model", "duration", "sir"], sort=False):
        add("3b", g, sir, m, g.margin, "pair", duration=sec, split=split)

    # Dev-calibrated per-candidate activation thresholds. Mixed waveforms never receive a target ID.
    def best_threshold(scores, truth):
        candidates = np.unique(
            np.quantile(np.concatenate([list(v.values()) for v in scores]), np.linspace(0, 1, 101))
        )
        candidates = np.r_[candidates, np.nextafter(candidates[-1], np.inf)]

        def hits(th):
            return sum({s for s, v in d.items() if v >= th} == set(y) for d, y in zip(scores, truth))

        return max(candidates, key=lambda th: (hits(th), th))

    ml = []
    synthetic_thresholds = {}
    for m, g in mix.groupby("model"):
        dg = g[(g.split == "dev") & ~g.sir.isin(["weak_only", "strong_only"])]
        th = best_threshold(dg.scores, list(zip(dg.weak, dg.strong)))
        synthetic_thresholds[m] = float(th)
        for _, r in g.iterrows():
            truth = set(
                [r.weak]
                if r.sir == "weak_only"
                else [r.strong]
                if r.sir == "strong_only"
                else [r.weak, r.strong]
            )
            pred = {s for s, v in r.scores.items() if v >= th}
            ml.append(
                dict(
                    model=m,
                    pair=r.pair,
                    split=r.split,
                    duration=r.duration,
                    sir=r.sir,
                    threshold=th,
                    weak_hit=int(r.weak in pred),
                    strong_hit=int(r.strong in pred),
                    exact=int(pred == truth),
                    tp=len(pred & truth),
                    fp=len(pred - truth),
                    fn=len(truth - pred),
                )
            )
    pd.DataFrame(ml).to_csv(RESULTS / "acoustic-activity.csv.gz", index=False)
    raw = [
        ac[ac.kind == "meeting"][["uid", "split", "model", "scores", "pred"]],
        frame(RESULTS / "acoustic-diarizen-meeting.jsonl"),
    ]
    for n in ["classical", "neural", "phase-adapt", "neural-adapt"]:
        raw.append(frame(RESULTS / f"spatial-{n}-meeting.jsonl"))
    streams = pd.concat(raw, ignore_index=True).drop(columns="meeting", errors="ignore")
    streams = streams.merge(
        target[["uid", "meeting", "speaker", "active", "single", "bin"]], on="uid", validate="many_to_one"
    )
    setlang = frame(RESULTS / "language-qwen35b-sets.jsonl").rename(columns={"active": "chosen"})
    setlang = setlang.merge(ref, on="uid", validate="one_to_one")
    assert len(setlang) == len(target)
    streams["error"] = streams.pred != streams.speaker
    best_spatial = (
        streams[(streams.model.isin(SPATIAL)) & (streams.split == "dev") & streams.single]
        .groupby("model")
        .error.mean()
        .idxmin()
    )
    preds = []
    precision = []
    meeting_thresholds = {}
    for m, g in streams.groupby("model"):
        dev = g[(g.split == "dev") & ~g.single]
        th = best_threshold(dev.scores, dev.active)
        meeting_thresholds[m] = float(th)
        for _, r in g.iterrows():
            chosen = [s for s, v in r.scores.items() if v >= th]
            preds.append(dict(uid=r.uid, model=m, chosen=chosen, threshold=th, pred=r.pred))
    preds.extend(
        dict(uid=r.uid, model=r.model, chosen=r.chosen, threshold=None, pred=None)
        for r in setlang.itertuples()
    )
    sets = pd.DataFrame(preds).merge(target, on="uid")
    sets["correct"] = sets.apply(lambda r: set(r.chosen) == set(r.active), axis=1)
    sets[["uid", "role", "model", "active", "chosen", "correct", "pred", "threshold"]].to_json(
        RESULTS / "active-set-predictions.jsonl", orient="records", lines=True
    )
    for (split, m), g in sets[~sets.single].groupby(["role", "model"]):
        add("overlap_exact", g, split, m, 100 * g.correct, "meeting")
        for (meeting, sp), h in g.explode("candidates").groupby(["meeting", "candidates"]):
            act = h.active.map(lambda s: sp in s)
            pred = h.chosen.map(lambda s: sp in s)
            tp = sum(act & pred)
            precision.append(
                dict(
                    split=split,
                    meeting=meeting,
                    speaker=sp,
                    model=m,
                    tp=tp,
                    fp=sum(pred & ~act),
                    fn=sum(~pred & act),
                    recall=tp / sum(act) if sum(act) else None,
                    precision=tp / sum(pred) if sum(pred) else None,
                )
            )
    pd.DataFrame(precision).to_csv(RESULTS / "overlap-per-speaker.csv", index=False)
    for (split, m), g in streams[streams.single].groupby(["split", "model"]):
        add("single_saer", g, split, m, 100 * g.error, "meeting")
    best_set = {}
    for mod, pool in [("L", ["qwen35b-set"]), ("S", SPATIAL), ("A", [*VOICE, "diarizen"])]:
        dev = sets[(sets.role == "dev") & ~sets.single & sets.model.isin(pool)]
        best_set[mod] = dev.groupby("model").correct.mean().idxmax()
    best_single = {
        "L": leaders[leaders.single].groupby("model").error.mean().idxmin(),
        "S": best_spatial,
        "A": acoustic_main,
    }
    recovery_by_duration(target, sets, best_set)
    enrollment = pd.DataFrame(rows("enrollment"))
    enrollment["seconds"] = (enrollment.hi - enrollment.lo) / FS
    totals = enrollment.groupby(["meeting", "speaker"]).seconds.sum()
    support_rows = []
    for modality, model in best_set.items():
        test = sets[(sets.role == "test") & ~sets.single & (sets.model == model)]
        budget = [all(totals.loc[(r.meeting, s)] >= 10.0 for s in r.active) for r in test.itertuples()]
        for has_budget, g in test.groupby(np.asarray(budget)):
            support_rows.append(
                dict(
                    all_active_speakers_have_10s=has_budget,
                    modality=modality,
                    model=model,
                    **estimate(g, 100 * g.correct, "meeting"),
                )
            )
    pd.DataFrame(support_rows).to_csv(RESULTS / "enrollment-sensitivity.csv", index=False)
    interval_dev = sets[(sets.role == "dev") & ~sets.single & sets.model.isin(VOICE)]
    interval_best = dict(best_set, A=interval_dev.groupby("model").correct.mean().idxmax())
    interval_rows = []
    overlap_test = target[(target.role == "test") & ~target.single].set_index("uid")
    correctness = sets.pivot(index="uid", columns="model", values="correct").loc[overlap_test.index]
    for a, b in itertools.permutations(interval_best, 2):
        fail = ~correctness[interval_best[a]]
        hit = fail & correctness[interval_best[b]]
        interval_rows.append(
            dict(
                failed=a,
                recovered_by=b,
                model_a=interval_best[a],
                model_b=interval_best[b],
                recovered=int(hit.sum()),
                **estimate(overlap_test, 100 * hit, "meeting", fail),
            )
        )
    pd.DataFrame(interval_rows).to_csv(RESULTS / "interval-only-recovery.csv", index=False)
    failures_across_groups = []
    for group in ("single", "overlap"):
        targ = target[(target.role == "test") & (target.single == (group == "single"))].set_index("uid")
        oks = {}
        for mod in ("L", "S", "A"):
            if group == "overlap":
                g = sets[sets.model == best_set[mod]].set_index("uid")
                ok = g.correct
            elif mod == "L":
                g = lang[(lang.model == best_single["L"]) & (lang.condition == "ordered10")].set_index(
                    "uid"
                )
                ok = ~g.error
            else:
                g = streams[streams.model == best_single[mod]].set_index("uid")
                ok = ~g.error
            oks[mod] = ok.loc[targ.index]
        for a, b in itertools.permutations(oks, 2):
            fail = ~oks[a]
            add(
                "3c",
                targ,
                a,
                b,
                100 * (fail & oks[b]),
                "meeting",
                fail,
                split=group,
                successes=int(sum(fail & oks[b])),
            )
        failed = ~(oks["L"] | oks["S"] | oks["A"])
        add("all_fail", targ, group, "all", 100 * failed, "meeting", failures=int(failed.sum()))
        failures_across_groups.append(targ[["meeting"]].assign(failed=failed))
    combined = pd.concat(failures_across_groups)
    add(
        "all_fail",
        combined,
        "all",
        "all",
        100 * combined.failed,
        "meeting",
        failures=int(combined.failed.sum()),
    )
    pd.DataFrame(estimates).to_csv(PLOT, index=False)
    selection = dict(
        text_main=text_main,
        single=best_single,
        overlap=best_set,
        overlap_interval=interval_best,
        acoustic_panel=acoustic_main,
        meeting_thresholds=meeting_thresholds,
        synthetic_thresholds=synthetic_thresholds,
    )
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


if __name__ == "__main__":
    collect()
