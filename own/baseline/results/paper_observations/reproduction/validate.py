"""Independent spot checks of the protected-capacity bound, sample draw, words and output media."""

import hashlib, subprocess, tempfile
import pymupdf
from pathlib import Path
from itertools import combinations
from plates import PLATES
import numpy as np
import pandas as pd
from PIL import Image
from rapidfuzz.distance import Levenshtein
from common import MAN, OUT, SEED, lines, read, js, sha
from derive import csv


def independent_capacity():
    d = csv("06_recoverability/temporal_capacity.csv.gz")
    orig = csv("01_failure_landscape/activity_turns.csv.gz")
    ss = {s["session"]: s for s in lines(MAN) if s["dataset"] == "notsofar"}
    tested = 0
    for model in d.model.unique():
        q = d[d.model == model]
        mixed = q.groupby("status", group_keys=False).sample(n=12, random_state=SEED)
        for x in mixed.itertuples():
            o = orig[(orig.model == model) & (orig.session == x.session)]
            r = o[o.utterance_id == x.utterance_id].iloc[0]
            ref = ss[x.session]["utterances"]
            f = read(r.source)
            if isinstance(f, dict):
                f = (
                    f["diarization"]["unknown"]
                    if model == "Community-1"
                    else f.get("SC_initialized_NSD", f.get("segments"))
                )
            ms = {str(v.speaker): str(v.slot) for v in o.dropna(subset=["slot"]).itertuples()}
            intervals = [(a, b) for a, b in ss[x.session]["uem"]]
            events = sorted(
                {
                    r.start,
                    r.end,
                    *[t for row in [*ref, *f] for t in (row["start"], row["end"]) if r.start < t < r.end],
                    *[t for ab in intervals for t in ab if r.start < t < r.end],
                }
            )
            dur = avail = 0
            for a, b in zip(events, events[1:]):
                t = (a + b) * 0.5
                if not any(l <= t < h for l, h in intervals):
                    continue
                dur += b - a
                active = {str(v["speaker"]) for v in ref if v["start"] <= t < v["end"]}
                pred = {str(v["speaker"]) for v in f if v["start"] <= t < v["end"]}
                reserved = {ms[k] for k in active - {str(r.speaker)} if k in ms}
                if pred - reserved:
                    avail += b - a
            assert np.isclose(avail / dur, x.safe, atol=1e-7), x
            tested += 1
    return tested


def main():
    scope = csv("00_inventory/qualified_scope.csv")
    assert len(scope) == 6
    census = csv("00_inventory/recounted_turns.csv.gz")
    assert len(census) == 90922 and not census.duplicated(["dataset", "session", "utterance_id"]).any()
    bounds = csv("tables/protected_capacity.csv")
    assert (
        bounds.groupby(["model", "denominator"])["count"].sum()
        == bounds.groupby(["model", "denominator"]).n.first()
    ).all()
    spot = independent_capacity()
    g = csv("03_spatial_effectiveness/paired_bearings.csv")
    assert g.groupby("room").size().eq(16).all() and g.room.nunique() == 6
    a = csv("03_spatial_effectiveness/spatialnet_words.csv.gz")
    assert a.energy.sum() == 21613 and a.words.sum() == 96585
    p = csv("06_recoverability/target_probe.csv.gz")
    m = csv("01_failure_landscape/estimated_path_words.csv.gz").query("stage_word=='separated'")
    m["hash"] = m.utterance_id.map(lambda v: hashlib.sha256(f"{SEED}/{v}".encode()).hexdigest())
    assert set(m.sort_values("hash").groupby(["session", "adequate"]).head(8).utterance_id) == set(
        p.utterance_id
    )
    assert len(p) == 384 and p.groupby("utterance_id").size().eq(6).all()
    assert all(
        Levenshtein.distance(v.reference.split(), str(v.hypothesis).split() if pd.notna(v.hypothesis) else [])
        == v.edits
        for v in p.itertuples()
    )
    w = csv("01_failure_landscape/estimated_path_words.csv.gz").pivot(
        index="utterance_id", columns="stage_word", values="edits"
    )
    assert ((w.raw > 0) & (w.separated == 0)).sum() == 79 and ((w.raw == 0) & (w.separated > 0)).sum() == 13
    v = csv("04_channel_ablation/channel_turns.csv.gz")
    assert v[v.action.str.startswith("wide")].groupby("action").size().eq(873).all()
    buys = csv("07_compute_tradeoff/optimizer_recheck.csv")
    assert len(buys) == 8
    em = csv("tables/complementarity.csv")
    assert len(em) == 10
    assert not csv("05_model_complementarity/matched_turns.csv.gz").source.str.startswith("/dev/shm").any()
    index = csv("00_inventory/source_index.csv")
    assert index.sha256.str.len().eq(64).all()
    media = []
    ledger = csv("05_model_complementarity/model_evidence_by_turn.csv.gz")
    assert len(ledger) == 61 and ledger.session.nunique() == 18
    assert ledger.phase_start_s.notna().sum() == 33 and ledger.phase_window_fully_inside_asr_crop.sum() == 12
    three_actions = ledger[["mca_gain", "spatialnet_gain", "arraydps_gain"]].any(axis=1)
    assert three_actions.sum() == 11 and ledger.id_confirmed_lexical_recovery.sum() == 6
    assert ledger.mca_gain_with_id_and_no_extra_words.sum() == 4
    contained = ledger[ledger.phase_window_fully_inside_asr_crop]
    assert (
        contained.phase_oracle_enrollment_correct.sum() == 8
        and ledger.beyond_der_full_turn_coverage.ge(0.5).sum() == 26
    )
    co = csv("tables/overlapping_turn_outcomes.csv")
    assert (
        co[["recovered_targets", "overlap_other", "overlap_originally_exact", "overlap_lost_exact"]]
        .eq([79, 70, 9, 1])
        .all()
        .all()
    )
    geometry = csv("tables/patse_paired_queries.csv")
    assert geometry.groupby("angle").both_targets.sum().tolist() == [0, 3, 5, 6, 6, 6, 6, 6]
    assert (
        len(geometry) == 48 and geometry.both_targets.eq(geometry.first_target & geometry.second_target).all()
    )
    strata = csv("tables/spatialnet_paired_wer.csv")
    assert strata.query("measure=='energy'").edits.sum() == 21613
    assert strata.query("measure=='raw'").words.sum() == 96585
    attribution = csv("tables/attributed_recovery.csv")
    for corpus in ["libricss", "notsofar"]:
        truth = em[(em.action == "mca") & (em.dataset == corpus)].iloc[0]
        assert list(attribution[attribution.dataset == corpus]["count"]) == [
            truth.gain,
            truth.confirmed,
            truth.clean_id_gain,
        ]
    control = csv("tables/budget_order_controls.csv").set_index("policy")
    draws = csv("07_compute_tradeoff/random_fixed7_controls.csv.gz")
    assert (draws.action_seconds <= control.action_cap_seconds.iloc[0]).all()
    assert not draws.duplicated(["control", "draw"]).any()
    for policy, g in draws.groupby("control"):
        assert np.array_equal(
            g.net.quantile([0.025, 0.5, 0.975]).to_numpy(),
            control.loc[policy, ["low", "net", "high"]].to_numpy(),
        )
    assert (
        control.loc["Same condition mix", "low"]
        <= control.loc["low_margin_channel7", "net"]
        <= control.loc["Same condition mix", "high"]
    )
    word_metric = csv("tables/core_transcription.csv")
    assert word_metric.groupby("dataset").words.nunique().eq(1).all()
    # Agreement with the separately saved per-case scorer, including words on unassigned streams.
    from common import OLD, MET

    archive = pd.read_csv(OLD / "matched_summary.csv").query("cohort=='all' and action!='channel1'")
    merged = word_metric.merge(
        archive, left_on=["dataset", "model"], right_on=["dataset", "action"], validate="one_to_one"
    )
    assert len(merged) == 8 and np.allclose(merged.value, merged.cpWER_all)
    loc = csv("tables/core_localization.csv")
    assert loc.groupby("profile").correct.sum().to_dict() == {"raw": 9107, "common_peak": 9461}
    recordings = csv("01_failure_landscape/core_der_by_meeting.csv.gz")
    archive_der = pd.read_csv(MET / "baseline_qualification/beyond_der/sessions.csv").query(
        "profile=='dev_selected'"
    )
    local = recordings.query("model=='Beyond DER'").merge(archive_der, on="session", validate="one_to_one")
    assert len(local) == 93 and np.allclose(local.all_errors / local.reference_speaker_seconds_x, local.DER)
    pymupdf.TOOLS.set_small_glyph_heights(True)
    expected = {
        "figures_main": [
            "01_six_baselines",
            "02_turn_evidence",
            "03_overlap",
            "04_recovery_damage",
            "05_two_speakers",
            "06_scoring_rule",
            "07_meeting_example",
        ],
        "figures_supplementary": [
            "S1_spatial_evidence",
            "S2_microphone_budget",
            "S3_which_recordings",
            "S4_failure_landscape",
            "S5_speaker_coverage",
            "S6_model_comparison",
            "S7_target_access",
            "S8_spatial_conditions",
            "S9_attributed_recovery",
        ],
        "tables": ["six_baselines"],
    }
    common = csv("05_model_complementarity/shared_turns.csv.gz")
    assert common.utterance_id.is_unique and set(common.utterance_id) == set(ledger.utterance_id)
    assert common.groupby("case").speaker.nunique().eq(2).all() and common.words.sum() == 259
    joined = common.merge(ledger, on=["case", "session", "utterance_id"], validate="one_to_one")
    for k in ("spatialnet", "mca", "arraydps", "raw"):
        assert joined[k].eq(joined[k + "_word_edits"]).all()
    case_scores = csv("05_model_complementarity/shared_clip_words.csv.gz")
    assert case_scores.groupby("case").words.nunique().eq(1).all()
    d = common.groupby("case")[["raw", "spatialnet", "mca", "arraydps", "patse"]].sum()
    for e in case_scores.itertuples():
        assert e.errors == d.loc[e.case, e.model] + e.unassigned
    frames = csv("05_model_complementarity/shared_frames.csv.gz")
    assert len(frames) == 288 and np.allclose(frames[["silence", "single", "overlap"]].sum(axis=1), 0.25)
    for r in common.itertuples():
        frame = frames[frames.case.eq(r.case)]
        widths = (np.minimum(frame.end, r.end) - np.maximum(frame.start, r.start)).clip(lower=0)
        assert np.isclose(widths.sum(), r.end - r.start)
        for profile in ("raw", "peak"):
            assert np.isclose(
                widths[frame[profile + "_bin"].ne(37)].sum() / widths.sum(), getattr(r, "phase_" + profile)
            )
    assert (common.phase_peak.ge(0.5 - 1e-8).sum(), common.mca.eq(0).sum(), common.patse.eq(0).sum()) == (
        61,
        15,
        1,
    )
    assert not csv("tables/shared_complete_speakers.csv").query("family==0").complete.eq(2).any()
    for folder, names in expected.items():
        pdfs = sorted((OUT / folder).glob("*.pdf"))
        assert [p.stem for p in pdfs] == names
        for pdf in pdfs:
            svg = pdf.with_suffix(".svg")
            png = pdf.with_suffix(".png")
            with Image.open(png) as im:
                assert im.size[0] >= 2500 and im.info["dpi"][0] >= 300
            assert b"<svg" in svg.read_bytes()[:1100] and b"<image " not in svg.read_bytes()
            with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
                path = Path(tmp) / "page"
                subprocess.run(
                    ["pdftoppm", "-r", "144", "-png", "-singlefile", str(pdf), str(path)], check=True
                )
                with Image.open(path.with_suffix(".png")) as im:
                    assert np.asarray(im).mean() < 253 and im.width > 1000
            text = subprocess.check_output(["pdftotext", str(pdf), "-"], text=True)
            if folder == "figures_main" and pdf.stem != "01_six_baselines":
                native_order = subprocess.check_output(["pdftotext", "-raw", str(pdf), "-"], text=True)
                compact = "".join(native_order.split())
                assert all("".join(name.split()) in compact for name in scope.model), pdf
            if folder == "tables":
                assert all(name in text for name in scope.model)
            else:
                assert "(a)" in text and "(b)" in text and ("NOTSOFAR" in text or "LibriCSS" in text)
            fonts = subprocess.check_output(["pdffonts", str(pdf)], text=True).splitlines()[2:]
            assert fonts and all(
                "TimesNewRomanPS" in row and row.split()[-5:-2] == ["yes", "yes", "yes"] for row in fonts
            )
            with pymupdf.open(pdf) as doc:
                page = doc[0]
                words = page.get_text("words", clip=pymupdf.INFINITE_RECT())
                assert all(
                    x0 >= 2 and y0 >= 2 and x1 <= page.rect.width - 2 and y1 <= page.rect.height - 2
                    for x0, y0, x1, y1, *_ in words
                ), pdf
                for word, other in combinations(words, 2):
                    a, b = pymupdf.Rect(word[:4]), pymupdf.Rect(other[:4])
                    assert (a & b).get_area() <= 0.12 * min(a.get_area(), b.get_area()), (
                        pdf,
                        word[4],
                        other[4],
                    )
                label = next(row[2] for row in PLATES if row[1] == pdf.stem)
                assert label in text and len(doc) == 1

            media.append(
                dict(
                    figure=pdf.stem,
                    width_inches=7.1,
                    pdf_sha256=sha(pdf),
                    svg_sha256=sha(svg),
                    png_sha256=sha(png),
                )
            )
    with pymupdf.open(OUT / "observation_report/figure_collection.pdf") as book:
        assert len(book) == len(PLATES)
        for page, (folder, name, label, _) in zip(book, PLATES):
            with pymupdf.open(OUT / folder / (name + ".pdf")) as original:
                assert page.get_pixmap().samples == original[0].get_pixmap().samples
    with pymupdf.open(OUT / "observation_report/main_figures.pdf") as main_book:
        assert len(main_book) == 7
        for i, (folder, name, *_) in enumerate(PLATES[:7]):
            assert folder == "figures_main"
            with pymupdf.open(OUT / folder / (name + ".pdf")) as original:
                assert main_book[i].get_pixmap().samples == original[0].get_pixmap().samples
    js(
        dict(
            census_turns=len(census),
            protected_capacity_independent_interval_checks=spot,
            matched_crop_outcomes=em[["dataset", "action", "gain", "damage"]].to_dict("records"),
            matched_asr_turns=len(w),
            probe_decodes=len(p),
            sample_seed=SEED,
            input_files=len(index),
            figures=media,
        ),
        "reproduction/validation.json",
    )


if __name__ == "__main__":
    main()
