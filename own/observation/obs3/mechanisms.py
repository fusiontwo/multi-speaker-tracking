"""Paired contrasts and out-of-sample tests of proposed failure mechanisms."""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from score import frame, estimate, VOICE, both_localized
from language import RESULTS, rows
from manifest import HERE


def main():
    out = []

    def add(domain, contrast, g, values, cluster, scale=1, **meta):
        out.append(
            dict(experiment=domain, contrast=contrast, **meta, **estimate(g, scale * values, cluster))
        )

    sp = pd.concat(
        frame(RESULTS / f"spatial-{n}.jsonl") for n in ["neural", "neural-adapted", "phase", "classical"]
    )
    for m, both in sp.groupby("model"):
        test = both[both.split == "test"].copy()
        dev = both[both.split == "dev"].copy()
        p = test.pivot(index="pair", columns=["angle", "sir"], values="weak")
        for name, left, right in [
            ("angle_90_minus_5_at_0dB", (90, 0), (5, 0)),
            ("SIR_0_minus_-24_at_90", (90, 0), (90, -24)),
        ]:
            g = p.reset_index()
            add("spatial", name, g, (p[left] - p[right]).to_numpy(), "pair", 100, model=m)
        # Saturated angle x SIR baseline. Compare paired held-out log loss after adding bandwise similarity.
        fields = ["rho_low", "rho_high"]
        mu = dev[fields].mean()
        sd = dev[fields].std()

        def features(g):
            cond = pd.get_dummies(g.angle.astype(str) + "_" + g.sir.astype(str)).to_numpy(float)
            return cond, np.column_stack([cond, (g[fields] - mu) / sd])

        outcomes = [("test_logloss_reduction_adding_band_rho", 1 - dev.exact, 1 - test.exact)]
        if m.endswith(" + head"):
            outcomes.append(
                (
                    "direct_localization_logloss_reduction_adding_band_rho",
                    ~both_localized(dev),
                    ~both_localized(test),
                )
            )
        for name, y_dev, y_test in outcomes:
            if len(np.unique(y_dev)) < 2:
                out.append(
                    dict(
                        experiment="spatial",
                        model=m,
                        contrast=name,
                        status="one outcome class in development",
                    )
                )
                continue
            loss = []
            for d, t in zip(features(dev), features(test)):
                reg = LogisticRegression(C=2, max_iter=500).fit(d, y_dev)
                prob = reg.predict_proba(t)[:, 1].clip(1e-8, 1 - 1e-8)
                loss.append(-np.where(y_test, np.log(prob), np.log1p(-prob)))
            add("spatial", name, test, loss[0] - loss[1], "pair", model=m)
    native = frame(RESULTS / "phase-native-single.jsonl")
    dev = native[(native.split == "dev") & (native.native_argmax < 37)]
    native = native[native.split == "test"]
    # Direction bins follow the decoding convention in the released localization notebook.
    angle = native.native_argmax * 360 / 37
    hit = (native.native_argmax < 37) & (abs((angle - native.truth + 180) % 360 - 180) <= 20)
    add(
        "spatial",
        "native_single_direction_recall_at_20deg",
        native,
        hit,
        "pair",
        100,
        model="PhaseCoder native",
    )
    # One independent coordinate-calibration check with the original single-source output.
    # Choose rotation/reflection on development alone by mean circular error.
    dev_angle = dev.native_argmax.to_numpy() * 360 / 37

    def calibration_error(transform):
        sign, offset = transform
        return np.abs((sign * dev_angle + offset - dev.truth.to_numpy() + 180) % 360 - 180).mean()

    sign, offset = min(((s, b) for s in [1, -1] for b in range(360)), key=calibration_error)
    calibrated = (native.native_argmax < 37) & (
        abs((sign * angle + offset - native.truth + 180) % 360 - 180) <= 20
    )
    add(
        "spatial",
        "dev_axis_calibrated_single_direction_recall_at_20deg",
        native,
        calibrated,
        "pair",
        100,
        model="PhaseCoder native",
        azimuth_sign=sign,
        offset_degrees=offset,
    )
    alias = frame(RESULTS / "spatial-coincident-oracle.jsonl")
    voice = frame(RESULTS / "spatial-coincident-acoustic.jsonl")
    assert set(alias.waveform_sha256) == set(voice.waveform_sha256) and len(alias) == len(voice) == 400
    signatures = alias.groupby("pair").agg(
        count=("speaker", "size"),
        speakers=("speaker", "nunique"),
        oracle_inputs=("oracle_sha256", "nunique"),
        waves=("waveform_sha256", "nunique"),
    )
    assert (signatures.to_numpy() == [2, 2, 1, 2]).all()
    add(
        "spatial",
        "coincident_oracle_ceiling_percent",
        signatures.reset_index(),
        np.full(len(signatures), 50.0),
        "pair",
        model="Exact registered and active directions",
    )
    for flag in ["choice_correct", "exact"]:
        add(
            "spatial",
            "coincident_acoustic_" + flag,
            voice,
            voice[flag],
            "pair",
            100,
            model=voice.model.iloc[0],
        )
    for model in ["neural", "phase"]:
        bands = frame(RESULTS / f"spatial-bands-{model}.jsonl")
        assert len(bands) == 800 and bands.actual_sir.abs().max() < 1e-4
        for metric in ["weak", "exact"]:
            p = bands.pivot(index="pair", columns="band", values=metric)
            for band in ["full", "300-1000Hz", "2000-3200Hz", "identical_channels"]:
                add(
                    "spatial",
                    "band_intervention_" + metric,
                    p.reset_index(),
                    p[band],
                    "pair",
                    100,
                    model=model,
                    band=band,
                )
                if band != "full":
                    add(
                        "spatial",
                        "band_minus_full_" + metric,
                        p.reset_index(),
                        p[band] - p["full"],
                        "pair",
                        100,
                        model=model,
                        band=band,
                    )
    for m in VOICE:
        mix = frame(RESULTS / f"acoustic-{m}-interference.jsonl")
        if "coactive_fraction" not in mix:
            raise RuntimeError("Missing crop activity audit")
        test = mix[mix.split == "test"]
        # Supply the interferer's identity and compare the target against two inactive candidates.
        full = test[(test.duration == 2) & (test.sir != "strong_only")].copy()
        correct = []
        for r in full.itertuples():
            remaining = {k: v for k, v in r.scores.items() if k != str(r.strong)}
            assert len(remaining) == 3 and str(r.weak) in remaining
            top = max(remaining.values())
            winners = {k for k, score in remaining.items() if score == top}
            correct.append((str(r.weak) in winners) / len(winners))
        full["target_choice"] = correct
        for level, g in full.groupby("sir", sort=False):
            add(
                "acoustic", "target_choice_given_interferer", g, g.target_choice, "pair",
                100, model=m, duration=2.0, sir=level,
            )
        for sec in (0.25, 0.5, 0.75, 1.0, 2.0):
            p = test[test.duration == sec].pivot(index="pair", columns="sir", values="margin")
            for name, v in [
                ("M_0_minus_M_-24", p[0] - p[-24]),
                ("clean_minus_M_equal", p["weak_only"] - p[0]),
                ("negative_margin_at_-24", 100 * (p[-24] < 0)),
            ]:
                add("acoustic", name, p.reset_index(), v, "pair", model=m, duration=sec)
        clean = test[test.sir == "weak_only"].pivot(index="pair", columns="duration", values="margin")
        add(
            "acoustic",
            "clean_M_2s_minus_.25s",
            clean.reset_index(),
            clean[2] - clean[0.25],
            "pair",
            model=m,
        )
        masked = test[test.sir == -24].pivot(index="pair", columns="duration", values="margin")
        add(
            "acoustic",
            "masked_M_2s_minus_.25s",
            masked.reset_index(),
            masked[2] - masked[0.25],
            "pair",
            model=m,
        )
    # Descriptive signal measurements from one physical replay. Inference cannot resample independent meetings here.
    sim = pd.read_csv(HERE.parent / "obs1/sweep_similarity.csv")
    sim = sim[sim.start_seat != sim.end_seat].copy()
    sim["pair"] = ["+".join(map(str, sorted((a, b)))) for a, b in zip(sim.start_seat, sim.end_seat)]
    sim["rho"] = np.sqrt(sim.squared_similarity)
    summary = sim.assign(
        band=np.select([sim.frequency_hz < 1000, sim.frequency_hz >= 2000], ["low", "high"], default="mid")
    ).pivot_table(index="pair", columns="band", values="rho")
    q = pd.read_csv(HERE.parent / "obs1/pair_windows.csv")
    q["pair"] = ["+".join(map(str, sorted((a, b)))) for a, b in zip(q.seat_a, q.seat_b)]
    q["joint_fit"] = [
        set(v[:2]) == set(v[2:]) for v in q[["seat_a", "seat_b", "joint_a", "joint_b"]].to_numpy()
    ]
    real = (
        q.groupby("pair")
        .agg(n_windows=("end_frame", "size"), joint_fit=("joint_fit", "mean"))
        .join(summary)
    )
    for m in ["phase", "neural"]:
        d = frame(RESULTS / f"uma-{m}.jsonl")
        real[m] = d.groupby("pair").exact.mean()
        loc = frame(RESULTS / f"locata-{m}.jsonl")
        for sources, g in loc.groupby("n"):
            out.append(
                dict(
                    experiment="locata",
                    contrast="direction_recall_at_20deg",
                    model=m,
                    sources=sources,
                    **estimate(g, 100 * g.hits, "recording", g.n),
                )
            )
    real.to_csv(RESULTS / "uma-seat-pairs.csv")
    pd.DataFrame(out).to_csv(RESULTS / "mechanisms.csv", index=False)
    stat = {}
    witnesses = []
    reference = frame(RESULTS / "language-qwen30b-ref-oracle.jsonl")
    reference = reference[reference.role == "test"].copy()
    targets = {r["uid"] for r in rows("targets") if r["role"] == "test"}
    key = {r["uid"]: r["speaker"] for r in rows("scoring_key")}
    reference["speaker"] = reference.uid.map(key)
    assert len(reference) == 4 * len(targets)
    for condition, g in reference.groupby("condition"):
        assert set(g.uid) == targets
        counts = g.groupby("prompt_sha256").speaker.value_counts().groupby(level=0).agg(["sum", "max"])
        stat[condition] = dict(n=len(g), unavoidable_errors=int((counts["sum"] - counts["max"]).sum()))
        for digest, group in g.groupby("prompt_sha256"):
            if group.speaker.nunique() > 1:
                witnesses.extend(
                    dict(condition=condition, prompt_sha256=digest, uid=t.uid, speaker=t.speaker)
                    for t in group.itertuples()
                )
    (RESULTS / "language-bounds.json").write_text(json.dumps(stat, indent=2) + "\n")
    pd.DataFrame(witnesses).to_csv(RESULTS / "language-collision-witnesses.csv", index=False)


if __name__ == "__main__":
    main()
