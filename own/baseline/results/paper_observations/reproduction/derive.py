"""Build publication estimands by joining recording-level and turn-level witnesses."""

import json
from itertools import permutations
import numpy as np
import pandas as pd
import soundfile as sf
from common import BASE, OLD, MET, OUT, ratio, save, read, lines
from evaluation.metrics import si_sdr


def csv(p):
    return pd.read_csv(OUT / p, keep_default_na=False, na_values=[""])


def put(rows, f):
    save(pd.DataFrame(rows), "tables/" + f + ".csv")


def spatial():
    d = (
        csv("03_spatial_effectiveness/paired_bearings.csv")
        .query("source==0")
        .rename(columns={"room": "group"})
    )
    put([dict(angle=angle, **ratio(g, "gain")) for angle, g in d.groupby("angle")], "bearings")
    wide = d.pivot(index="group", columns="angle", values="gain")
    put(
        [
            dict(
                contrast=f"{a} minus {b} deg",
                **ratio((wide[a] - wide[b]).rename("effect").reset_index(), "effect"),
            )
            for a, b in [(120, 15), (90, 0), (180, 120)]
        ],
        "paired_angle_effects",
    )
    d = pd.DataFrame(lines(MET / "phasecoder_probe_all_test/predictions.jsonl")).rename(
        columns={"leakage_group": "group"}
    )
    assert (d.correct == (d.speaker == d.predicted_speaker)).all() and d.oracle_enrollment.all()
    assert d.groupby(["session", "utterance_id"]).feature.nunique().eq(5).all()
    rows = []
    for category, scope in [("all", d), ("enrolled", d[d.enrolled]), ("unenrolled", d[~d.enrolled])]:
        for feature, g in scope.groupby("feature"):
            rows.append(dict(cohort=category, feature=feature, **ratio(g, "correct")))
        v = scope.pivot(index=["group", "utterance_id"], columns="feature", values="correct").astype(float)
        rows.append(
            dict(
                cohort=category,
                feature="PhaseCoder minus IPD",
                **ratio((v.PhaseCoder - v.IPD).rename("delta").reset_index(), "delta"),
            )
        )
    put(rows, "phase_probe")
    rows = []
    for i in range(3):
        new = OLD / "validation/arraydps" / f"scene{i}"
        old = MET / "independent_audit/arraydps" / f"scene{i}"
        ref = np.load(new / "truth.npz")["ref"]
        assert np.array_equal(ref, np.load(old / "truth.npz")["ref"])
        x, sr = sf.read(new / "input.wav")
        assert sr == 8000
        release = (new if i == 0 else old) / "release_adapter"
        output = [sf.read(release / f"trial0_reference_s{k}.wav")[0] for k in (0, 1)]
        matrix = np.array([[si_sdr(r, o) for o in output] for r in ref])
        perm = max(permutations([0, 1]), key=lambda ij: sum(matrix[j, k] for j, k in enumerate(ij)))
        for j, k in enumerate(perm):
            raw = si_sdr(ref[j], x[:, 0])
            v = matrix[j, k]
            rows.append(
                dict(
                    scene=i,
                    source=j,
                    slot=k,
                    raw=raw,
                    sisdr=v,
                    gain=v - raw,
                    reference=str(new / "truth.npz"),
                    output=str(release / f"trial0_reference_s{k}.wav"),
                )
            )
    put(rows, "array_sources")


def coverage():
    t = csv("01_failure_landscape/activity_turns.csv.gz")
    t = t[t.session.isin(t[t.model == "MCA / NSD"].session)].copy()
    rows = []
    for model, g in t.groupby("model"):
        for thr in [0.05, 0.5]:
            miss = g[g.coverage < thr]
            for k, v in [
                ("All turns", g),
                ("Mapped below threshold", miss),
                ("One other slot covers half", miss[miss.best_slot >= 0.5]),
                ("Across slots only", miss[(miss.best_slot < 0.5) & (miss.any_coverage >= 0.5)]),
                ("Insufficient speech time", miss[miss.any_coverage < 0.5]),
                ("No activity at all", miss[miss.any_coverage == 0]),
                ("No globally mapped roster slot", miss[~miss.roster_matched]),
            ]:
                rows.append(
                    dict(
                        model=model,
                        cut=thr,
                        status=k,
                        turns=len(v),
                        groups=v.group.nunique(),
                        den=len(g) if k in ["All turns", "Mapped below threshold"] else len(miss),
                    )
                )
    put(rows, "coverage_bounds")
    x = csv("01_failure_landscape/estimated_path_words.csv.gz")
    w = x.query("stage_word=='separated'").merge(
        x.query("stage_word=='raw'")[["utterance_id", "edits"]].rename(columns={"edits": "original"}),
        validate="one_to_one",
    )
    w["gain"] = (w.original > 0) & (w.edits == 0)
    w["damage"] = (w.original == 0) & (w.edits > 0)
    put(
        w.groupby("stage")
        .agg(
            turns=("edits", "size"),
            raw_exact=("original", lambda z: (z == 0).sum()),
            after_exact=("edits", lambda z: (z == 0).sum()),
            gain=("gain", "sum"),
            damage=("damage", "sum"),
            other_half=("best_slot", lambda z: (z >= 0.5).sum()),
            unmapped=("roster_matched", lambda z: (~z).sum()),
        )
        .reset_index(),
        "stage_changes",
    )


def complement():
    d = csv("05_model_complementarity/matched_turns.csv.gz")
    extras = csv("05_model_complementarity/unassigned_insertions.csv").groupby(["case", "action"]).I.sum()
    d = d.join(extras.rename("extra"), on=["case", "action"])
    d["extra"] = d.extra.fillna(0)
    ids = csv("06_recoverability/mca_fixed_identity.csv")
    d = d.merge(
        ids[
            [
                "case",
                "utterance_id",
                "id_confirmed_lexical_recovery",
                "temporal_capture",
                "prior_diarization_miss",
            ]
        ],
        on=["case", "utterance_id"],
        validate="many_to_one",
    )
    d["clean_id"] = d.recovery_success & d.id_confirmed_lexical_recovery & d.extra.eq(0)
    rows = []
    union = []
    for ds, q in d.groupby("dataset"):
        matrix = q.pivot(index=["group", "utterance_id"], columns="action", values="recovery_success")
        for action, g in q.groupby("action"):
            wins = g.recovery_success.sum()
            unique = (matrix[action] & matrix.sum(axis=1).eq(1)).sum()
            rows.append(
                dict(
                    dataset=ds,
                    action=action,
                    cases=g.case.nunique(),
                    groups=g.group.nunique(),
                    turns=len(g),
                    before_wrong=g.before_edits.gt(0).sum(),
                    gain=wins,
                    unique=unique,
                    damage=g.damage.sum(),
                    clean_id_gain=g.clean_id.sum() if action == "mca" else None,
                    confirmed=g.id_confirmed_lexical_recovery.sum() if action == "mca" else None,
                    partial=g.partial_clip.sum(),
                    **ratio(
                        g.assign(gain_=g.recovery_success, wrong=g.before_edits.gt(0)), "gain_", "wrong"
                    ),
                )
            )
        h = (
            q[q.action == "raw"]
            .set_index(["group", "utterance_id"])
            .join(matrix.sum(axis=1).rename("actions"))
            .reset_index()
        )
        for key, z in [
            ("all", h),
            ("at least 5% local census coverage", h[~h.utterance_miss]),
            ("severely missed by local census", h[h.utterance_miss]),
        ]:
            z = z[z.before_edits > 0].copy()
            z["recoverable"] = z.actions > 0
            union.append(
                dict(
                    dataset=ds,
                    stratum=key,
                    wrong=len(z),
                    union=z.recoverable.sum(),
                    exactly_one=(z.actions == 1).sum(),
                    multiple=(z.actions > 1).sum(),
                    none=(z.actions == 0).sum(),
                    **ratio(z, "recoverable"),
                )
            )
    put(rows, "complementarity")
    put(union, "action_union")
    # Use original recording assignment for the MC output; lexical best-permutation counts include cross-speaker matches.
    put(
        d.query("action=='mca'")
        .groupby(["dataset", "temporal_capture"])
        .agg(
            turns=("utterance_id", "size"),
            wrong=("before_edits", lambda v: (v > 0).sum()),
            gain=("recovery_success", "sum"),
            id_gain=("id_confirmed_lexical_recovery", "sum"),
        )
        .reset_index(),
        "mc_track_recovery",
    )


def channels():
    d = csv("04_channel_ablation/channel_turns.csv.gz")
    record = csv("04_channel_ablation/recording_cost_outcomes.csv")
    ks = ["session", "group", "utterance_id"]
    d = d.merge(
        d[d.action == "channel7"][ks + ["after"]].rename(columns={"after": "full"}),
        on=ks,
        validate="many_to_one",
    )
    rows = []
    subset = []
    for category, q in [
        ("all", d[d.action.str.startswith("channel")]),
        ("OV30", d[d.session.str.startswith("overlap_ratio_30.")]),
    ]:
        for a, g in q.groupby("action"):
            g = g.assign(
                smaller_only=(g.after >= 0.5) & (g.full < 0.5),
                full_only=(g.after < 0.5) & (g.full >= 0.5),
                adequate=g.after >= 0.5,
            )
            for k in ["gain", "damage", "smaller_only", "full_only", "adequate"]:
                subset.append(
                    dict(cohort=category, action=a, metric=k, count=int(g[k].sum()), **ratio(g, k))
                )
            if a == "channel7":
                subset.append(
                    dict(
                        cohort=category,
                        action="mono SC",
                        metric="adequate",
                        count=int(g.covered.sum()),
                        **ratio(g, "covered"),
                    )
                )
            v = record[(record.action == a) & record.session.isin(g.session)].copy()
            rows.append(
                dict(cohort=category, action=a, recordings=len(v), **ratio(v, "seconds", "audio_s"))
            )
    put(subset, "channel_outcomes")
    put(rows, "channel_rtf")
    # Turn-level exact-coverage oracle with fixed speaker assignment; no parent switches within this diagnostic.
    reg = d[d.action.str.startswith("channel")]
    wide = reg.pivot(index=ks, columns="action", values="after").reset_index()
    wide["either"] = wide[["channel2", "channel4", "channel7"]].max(axis=1) >= 0.5
    wide["gain_over_full"] = wide.either & (wide.channel7 < 0.5)
    put(
        [
            dict(
                metric="turnwise oracle over 2/4/7 minus full",
                count=wide.gain_over_full.sum(),
                **ratio(wide, "gain_over_full"),
            )
        ],
        "turnwise_channel_oracle",
    )
    bins = pd.cut(
        reg.overlap, [-0.001, 0.01, 0.25, 0.75, 1.00001], labels=["0–1%", "1–25%", "25–75%", "75–100%"]
    )
    put(
        reg.assign(overlap_bin=bins, win=(reg.after >= 0.5) & (reg.full < 0.5))
        .groupby(["action", "overlap_bin"], observed=True)
        .win.agg(["sum", "size"])
        .reset_index(),
        "subset_overlap",
    )
    # Replay model policies using new edit ledger, purchase list and original decision CPU time.
    v = csv("07_compute_tradeoff/crop_costs.csv")
    cost = v.set_index(["case", "action"])
    rows = []
    for p in pd.read_csv(OLD / "all_action_policies.csv.gz").itertuples():
        buy = json.loads(p.selected)
        r = cost.loc[[(i, a) for i, a in buy]] if buy else cost.iloc[:0]
        overhead = v[(v.dataset == p.dataset) & (v.action == "raw")].feature_s.sum() if p.fraction else 0
        sec = r.seconds.sum() + overhead + (p.selector_compute if p.fraction and not p.oracle else 0)
        assert np.isclose(sec, p.charged_additional_seconds) and (r.gain.sum(), r.damage.sum()) == (
            p.recovered_activity,
            p.damage_utterances,
        )
        rows.append(
            dict(
                dataset=p.dataset,
                policy=p.policy,
                fraction=p.fraction,
                seed=p.seed,
                seconds=sec,
                budget=p.budget_seconds,
                gain=int(r.gain.sum()),
                damage=int(r.damage.sum()),
                net=int(r.gain.sum() - r.damage.sum()),
                any_true_K=any(a == "arraydps" for _, a in buy),
            )
        )
    save(pd.DataFrame(rows), "07_compute_tradeoff/model_policy_replay.csv.gz")


def counterexamples():
    r = BASE / "results/research_direction"
    v = pd.read_csv(r / "auxiliary_reliability/candidate_scores.csv.gz")
    v = v.query("dataset=='libricss' and model=='directional' and purged_keep and split=='test'")
    rows = []
    for f in ["Acoustic-only", "Spatial-only", "Acoustic + Spatial"]:
        for label, g in v.groupby("label"):
            rows.append(
                dict(
                    probe="LibriCSS auxiliary",
                    policy=f,
                    cohort=label,
                    positive=int(g[f + "_frozen"].sum()),
                    units=len(g),
                )
            )
    h = pd.read_csv(r / "auxiliary_reliability/historical95_evidence.csv")
    for label, g in h.groupby("label"):
        rows.append(
            dict(
                probe="NOTSOFAR auxiliary",
                policy="Acoustic + Spatial",
                cohort=label,
                positive=g["Acoustic + Spatial_accept"].sum(),
                units=len(g),
            )
        )
    re = pd.read_csv(r / "return_events.csv").query("eligible and event=='long'")
    for f in ["keep", "acoustic", "spatial", "fusion", "fusion_gated"]:
        rows.append(
            dict(
                probe="Return ID",
                policy=f,
                cohort="eligible long",
                positive=int(re[f].sum()),
                units=len(re),
            )
        )
    for letter in ["A", "B", "C"]:
        z = pd.DataFrame(read(BASE / f"results/scope/evaluation/{letter}_events.json"))
        if letter == "A":
            for mode, g in z.groupby("mode"):
                rows.append(
                    dict(
                        probe="SCOPE A",
                        policy=mode,
                        cohort="detected actionable cases",
                        positive=int((g.truth & g.alarm).sum()),
                        units=int(g.truth.sum()),
                    )
                )
        elif letter == "B":
            for (mode, gate), g in z.groupby(["proposer", "gate"]):
                rows.append(
                    dict(
                        probe="SCOPE B",
                        policy=mode + "/" + gate,
                        cohort="useful accepted proposals",
                        positive=int((g.useful & g.state.eq("ACCEPT")).sum()),
                        units=len(g),
                    )
                )
        else:
            for mode, g in z.groupby("policy"):
                rows.append(
                    dict(
                        probe="SCOPE C",
                        policy=mode,
                        cohort="rows with a recorded arm",
                        positive=int(g.arm.notna().sum()),
                        units=len(g),
                    )
                )
    put(rows, "counterexamples")


if __name__ == "__main__":
    spatial()
    coverage()
    complement()
    channels()
    counterexamples()
