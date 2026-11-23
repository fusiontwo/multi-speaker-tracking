"""Match source recordings and annotation clocks without treating different tasks as a common score."""

import numpy as np
import pandas as pd
from common import MET, lines, save
from derive import csv


def overlapping_turns():
    """Which lexical recoveries coincide with damage to another already-correct speaker?"""
    word_paths = csv("01_failure_landscape/estimated_path_words.csv.gz")
    raw = word_paths.query("stage_word=='raw'")[
        ["session", "utterance_id", "speaker", "start", "end", "edits"]
    ]
    separated = word_paths.query("stage_word=='separated'")[["utterance_id", "edits"]]
    outcomes = raw.merge(separated, on="utterance_id", validate="one_to_one", suffixes=("_raw", "_separated"))
    recovered = outcomes[outcomes.edits_raw.gt(0) & outcomes.edits_separated.eq(0)]
    pairs = recovered.merge(outcomes, on="session", suffixes=("_target", "_other"))
    pairs["overlap_s"] = np.minimum(pairs.end_target, pairs.end_other) - np.maximum(
        pairs.start_target, pairs.start_other
    )
    pairs = pairs[(pairs.overlap_s > 0) & (pairs.speaker_target != pairs.speaker_other)]
    save(pairs, "06_recoverability/overlapping_turn_outcomes.csv.gz")
    summary = []
    for minimum in [0, 0.1, 0.25]:
        subset = pairs[pairs.overlap_s > minimum]
        protected = subset[subset.edits_raw_other.eq(0)]
        lost = protected[protected.edits_separated_other.gt(0)]
        summary.append(
            dict(
                minimum_overlap_s_exclusive=minimum,
                meetings=outcomes.session.nunique(),
                recovered_targets=len(recovered),
                overlap_other=subset.utterance_id_target.nunique(),
                overlap_originally_exact=protected.utterance_id_target.nunique(),
                overlap_lost_exact=lost.utterance_id_target.nunique(),
            )
        )
    save(pd.DataFrame(summary), "tables/overlapping_turn_outcomes.csv")


def main():
    overlapping_turns()
    matched = csv("05_model_complementarity/matched_turns.csv.gz").query("dataset=='notsofar'")
    keys = [
        "case",
        "session",
        "recording",
        "utterance_id",
        "start",
        "end",
        "crop_start",
        "crop_end",
        "partial_clip",
    ]
    turns = (
        matched.pivot(index=keys, columns="action", values="edits").reset_index().rename_axis(columns=None)
    )
    turns = turns.rename(
        columns={k: k + "_word_edits" for k in ["raw", "channel1", "mca", "spatialnet", "arraydps"]}
    )
    census = csv("00_inventory/recounted_turns.csv.gz").query("dataset=='notsofar'")
    turns = turns.merge(
        census[["session", "utterance_id", "coverage"]],
        on=["session", "utterance_id"],
        how="left",
        validate="one_to_one",
    ).rename(columns={"coverage": "beyond_der_full_turn_coverage"})
    phase = (
        pd.DataFrame(lines(MET / "phasecoder_probe_all_test/predictions.jsonl"))
        .query("feature=='PhaseCoder'")
        .copy()
    )
    phase["phase_start_s"] = phase.source_start_sample / 16000
    phase["phase_end_s"] = phase.phase_start_s + phase.source_samples.floordiv(4000) * 0.25
    turns = turns.merge(
        phase[["session", "recording", "utterance_id", "phase_start_s", "phase_end_s", "correct"]],
        how="left",
        on=["session", "recording", "utterance_id"],
        validate="one_to_one",
    )
    turns = turns.rename(columns={"correct": "phase_oracle_enrollment_correct"})
    turns["phase_window_fully_inside_asr_crop"] = (turns.phase_start_s >= turns.crop_start) & (
        turns.phase_end_s <= turns.crop_end
    )
    turns["patse_measured_target_bearing_available"] = False
    assert len(turns) == 61 and turns.recording.eq("mc_plaza_0").all()
    assert (
        turns[
            [
                "beyond_der_full_turn_coverage",
                "raw_word_edits",
                "mca_word_edits",
                "arraydps_word_edits",
                "spatialnet_word_edits",
            ]
        ]
        .notna()
        .all()
        .all()
    )
    ids = csv("06_recoverability/mca_fixed_identity.csv").query("dataset=='notsofar'")
    turns = turns.merge(
        ids[["case", "utterance_id", "id_confirmed_lexical_recovery"]],
        on=["case", "utterance_id"],
        validate="one_to_one",
    )
    extras = (
        csv("05_model_complementarity/unassigned_insertions.csv")
        .query("action=='mca'")
        .groupby("case")
        .I.sum()
    )
    turns["mca_unassigned_crop_words"] = turns.case.map(extras).fillna(0).astype(int)
    turns["mca_gain_with_id_and_no_extra_words"] = (
        turns.id_confirmed_lexical_recovery & turns.mca_unassigned_crop_words.eq(0)
    )
    actions = ["mca", "spatialnet", "arraydps"]
    for action in actions:
        turns[f"{action}_gain"] = turns.raw_word_edits.gt(0) & turns[f"{action}_word_edits"].eq(0)
        turns[f"{action}_loss"] = turns.raw_word_edits.eq(0) & turns[f"{action}_word_edits"].gt(0)
    assert (turns.id_confirmed_lexical_recovery <= turns.mca_gain).all()
    inside = turns[turns.phase_window_fully_inside_asr_crop]
    eligible = len(inside)

    def paired(action):
        return f"{turns[f'{action}_gain'].sum()} gained · {turns[f'{action}_loss'].sum()} lost"

    save(turns, "05_model_complementarity/model_evidence_by_turn.csv.gz")

    words = csv("03_spatial_effectiveness/spatialnet_words.csv.gz")
    counts = csv("00_inventory/census_sources.csv").query("dataset=='notsofar' and split=='test'")
    angles = csv("tables/paired_angle_effects.csv").iloc[0]
    probe = csv("tables/phase_probe.csv").query("cohort=='all' and feature=='PhaseCoder'").iloc[0]
    sources = csv("tables/array_sources.csv")
    mca = csv("tables/stage_changes.csv")
    shared = csv("05_model_complementarity/shared_turns.csv.gz")
    assert set(shared.utterance_id) == set(turns.utterance_id)
    fixed_gain = (shared.raw.gt(0) & shared.patse.eq(0)).sum()
    fixed_loss = (shared.raw.eq(0) & shared.patse.gt(0)).sum()
    total = len(turns)
    cells = [
        (
            "SpatialNet",
            "Enhances or separates speech",
            "LibriCSS · 4,479 turns, times given",
            f"Word error rate: {100 * words.raw.sum() / words.words.sum():.2f}% to {100 * words.energy.sum() / words.words.sum():.2f}%",
            paired("spatialnet"),
            "Output streams lack a persistent speaker ID.",
        ),
        (
            "MCA-DCF-DS",
            "Estimates activity and speech",
            "NOTSOFAR · 610 turns, local branch",
            f"Exact transcripts: {mca.gain.sum()} gained, {mca.damage.sum()} lost",
            paired("mca"),
            f"{turns.id_confirmed_lexical_recovery.sum()} retain the speaker ID. {turns.mca_gain_with_id_and_no_extra_words.sum()} have no unassigned words.",
        ),
        (
            "ArrayDPS",
            "Separates speech streams",
            "Six simulated sources · count given",
            f"Separation gain: +{sources.gain.min():.2f} to +{sources.gain.max():.2f} dB",
            paired("arraydps"),
            "Needs a source count. IDs are local to each clip.",
        ),
        (
            "PATSE",
            "Extracts a target by direction",
            "Six simulated rooms · direction given",
            f"120° vs. 15°: {angles.value:+.2f} dB target gain",
            f"{fixed_gain} gained · {fixed_loss} lost",
            "Fixed queries at 0° and 180°. True bearings are unknown.",
        ),
        (
            "PhaseCoder",
            "Estimates sound direction",
            "NOTSOFAR · labeled voice enrollment",
            f"Speaker ID correct: {100 * probe.value:.2f}% of {int(probe.n):,}",
            f"{shared.phase_peak.ge(0.5 - 1e-8).sum()}/{total} bearing\n{int(inside.phase_oracle_enrollment_correct.sum())}/{eligible} correct IDs",
            "A spatial match alone cannot certify who spoke.",
        ),
        (
            "Beyond DER",
            "Local speaker-count model",
            "NOTSOFAR · missing author pretraining",
            f"Estimated 6 speakers in {counts.predicted_count.eq(6).sum()}/{len(counts)} meetings",
            f"{turns.beyond_der_full_turn_coverage.ge(0.5).sum()}/{total} · covered",
            "Local counts cannot validate the authors’ model.",
        ),
    ]
    assert len(counts) == 129 and np.isfinite(angles.value)
    save(
        pd.DataFrame(
            cells,
            columns=[
                "model",
                "output",
                "native_condition",
                "measurement",
                "shared_turn_support",
                "interpretation",
            ],
        ),
        "tables/six_baselines.csv",
    )


if __name__ == "__main__":
    main()
