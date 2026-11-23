"""Verify the cohort joins, numerical endpoints, typography and final PDF pages."""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image

PACKAGE = Path(__file__).resolve().parents[1]
BASE = PACKAGE.parents[1]


def measure_checks(root):
    data = root / "data"

    def get(name, **options):
        return pd.read_csv(data / (name + ".csv"), **options)

    assets = get("input_hashes")
    assert not assets.path.duplicated().any()
    for row in assets.itertuples():
        with (BASE / row.path).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == row.sha256, row.path

    turns = get("AE_paired_turns")
    assert (
        len(turns) == 61
        and turns.uid.is_unique
        and turns.session.nunique() == 18
        and turns.words.sum() == 259
    )
    assert turns.partial_clip.sum() == 43
    q = turns[turns.overlap.ge(0.5 - 1e-8)]
    assert len(q) == 32 and q.session.nunique() == 16
    names = {"mca": "MCA-DCF-DS", "patse": "PATSE", "arraydps": "ArrayDPS", "spatialnet": "SpatialNet"}
    matrix = get("A_evidence", keep_default_na=False).set_index("model")
    assert set(matrix.index) == set(names.values()) | {"PhaseCoder", "Beyond DER"}
    assert matrix.denominator.eq(32).all()
    for col, model in names.items():
        assert int(matrix.loc[model, "exact_words"]) == q[col].eq(0).sum()
    for col, model in [("mca_track", "MCA-DCF-DS"), ("beyond", "Beyond DER")]:
        assert int(matrix.loc[model, "mapped_activity"]) == q[col].ge(0.5 - 1e-8).sum()
    actual_track = q.mca_track.ge(0.5 - 1e-8)
    old_track = q.archived_mca_coverage.ge(0.5 - 1e-8)
    assert actual_track.sum() == 23 and old_track.sum() == 17
    assert q.loc[old_track != actual_track, "session"].nunique() == 4
    assert (
        int(matrix.loc["MCA-DCF-DS", "linked_words"])
        == (q.mca.eq(0) & q.same_slot & actual_track).sum()
        == 4
    )
    assert (
        matrix.loc["PhaseCoder", "azimuth_accuracy"] == "Unverified" and (matrix == "N/A").sum().sum() == 16
    )
    b = get("B_overlap")
    assert len(b) == 20 and b.groupby("model").turns.sum().eq(22117).all()
    assert np.allclose(b.miss_pct, 100 * b.misses / b.turns)
    meetings = get("B_meeting_counts")
    assert meetings.session.nunique() == 93
    assert meetings.groupby("model")["size"].sum().eq(22117).all()
    cell = get("C_matched_cells")
    assert (
        cell.groupby("model").session.nunique().eq(93).all() and cell.groupby("model").size().eq(772).all()
    )
    assert (cell.weight == cell.size1 + cell.size4).all()
    gap = (
        cell.assign(v=(cell.sum1 / cell.size1 - cell.sum4 / cell.size4) * cell.weight)
        .groupby("model")
        .sum(numeric_only=True)
    )
    c = get("C_participation")
    model_names = {
        "MCA / NSD": "MCA-DCF-DS (local)",
        "Beyond DER": "Beyond DER (local)",
        "Turn oracle": "Best of both (oracle)",
        "Three-way oracle": "Best of three (oracle)",
    }
    gap.index = gap.index.map(lambda k: model_names.get(k, k))
    assert np.allclose((100 * gap.v / gap.weight).loc[c.model], c.gap_pp)
    effects = c.set_index("model").gap_pp
    assert np.allclose(
        effects.loc[
            ["Community-1", "MCA-DCF-DS (local)", "Best of both (oracle)", "Best of three (oracle)"]
        ],
        [18.958, 11.504, 19.238, 37.102],
        atol=0.001,
    )
    assert c.turns.eq(9734).all()
    timing = get("B_timing_control_meetings")
    assert timing.groupby("session").rotation.nunique().eq(3).all() and timing.session.nunique() == 93
    totals = timing.groupby("rotation").sum(numeric_only=True)
    assert totals.shared_misses.eq(6677).all() and totals.real_rescues.eq(2460).all()
    rates = get("B_timing_rates")
    assert np.allclose(rates.pct, [100 * 2460 / 6677, 100 * totals.rotated_rescues.mean() / 6677])
    assert (timing.same_turns <= timing[["real_rescues", "rotated_rescues"]].min(axis=1)).all()
    strata = (
        get("B_shared_misses")
        .query("coverage_threshold==0.5 and overlap_band=='>75–100'")
        .set_index("measure")
    )
    assert strata.loc["Both detect speech given both miss", "numerator"] == 6569
    # Cross-check the joined native rescoring against the frozen, separately produced turn ledger.
    archived = pd.read_csv(
        BASE / "results/paper_observations/01_failure_landscape/activity_turns.csv.gz",
        usecols=["utterance_id", "session", "model", "coverage", "any_coverage", "overlap"],
    )
    heavy = (
        archived.loc[archived.overlap.gt(0.75)]
        .pivot(index=["session", "utterance_id"], columns="model", values=["coverage", "any_coverage"])
        .dropna()
    )
    jointly_missed = heavy["coverage"].lt(0.5).all(axis=1)
    both_active = heavy["any_coverage"].ge(0.5).all(axis=1)
    assert (
        len(heavy) == 12477
        and jointly_missed.sum() == 6677
        and (jointly_missed & both_active).sum() == 6569
    )
    assert (
        totals.real_rescues.iloc[0] + strata.loc["Three-system oracle misses", "numerator"]
        == jointly_missed.sum()
    )
    union = get("A_output_union").set_index("overlap").loc["At least 50%"]
    assert union.any_four_exact == q[list(names)].eq(0).any(axis=1).sum() == union.mca_exact == 7
    assert union.tracked_without_any_exact == 23 and union.either_track == 28
    transitions = (
        get("E_recovery_by_track")
        .query("coverage_threshold==0.5 and transition=='gained'")
        .set_index("tracked")
    )
    assert transitions.numerator.reindex([False, True]).tolist() == [1, 78]
    assert transitions.denominator.reindex([False, True]).tolist() == [120, 361]
    assert np.allclose(transitions.pct, 100 * transitions.numerator / transitions.denominator)
    d = get("D_room_gains").pivot(index="room", columns="angle", values="gain_db")
    assert d.shape == (6, 8) and abs((d[120] - d[15]).mean() - 4.999475) < 0.000001
    e = get("E_replacements").set_index("model")
    for col, model in names.items():
        a, z = e.loc[model, ["gained", "lost"]]
        assert (a, z) == (
            (turns.raw.gt(0) & turns[col].eq(0)).sum(),
            (turns.raw.eq(0) & turns[col].gt(0)).sum(),
        )
    continuous = get("E_continuous_check")
    assert continuous[["turns", "gained", "lost"]].sum().tolist() == [610, 79, 13]
    assert len(set(continuous.session) & set(turns.session)) == 1
    f = get("F_sampled_turns")
    assert f.groupby("session").size().tolist() == [8] * 4 and f.iloc[:, 2:].sum().tolist() == [
        0,
        11,
        17,
        29,
    ]
    assert np.all(np.diff(f.iloc[:, 2:].astype(int), axis=1) >= 0)
    for table, metric in [
        (b, "miss_pct"),
        (c, "gap_pp"),
        (get("D_geometry"), "gain"),
        (get("F_oracle"), "exact"),
    ]:
        assert (table.lo <= table[metric]).all() and (table.hi >= table[metric]).all()
    return len(assets)


def page_check(page):
    assert not page.get_images(), "PDF contains raster graphics"
    for font in page.get_fonts():
        assert "TimesNewRoman" in font[3].replace(" ", "")
        assert page.parent.extract_font(font[0])[3], "Unembedded font"
    words = page.get_text("words")
    for i, word in enumerate(words):
        area = pymupdf.Rect(word[:4])
        assert page.rect.contains(area), word
        for other in words[i + 1 :]:
            other_area = pymupdf.Rect(other[:4])
            shared = (area & other_area).get_area()
            assert shared <= 0.12 * min(area.get_area(), other_area.get_area()), (word[4], other[4])
    return len(words)


def main(root):
    n = measure_checks(root)
    pymupdf.TOOLS.set_small_glyph_heights(True)
    plates = json.loads((PACKAGE / "captions/plates.json").read_text())
    observations = []
    for index, plate in enumerate(plates):
        base = root / plate["path"]
        pdf = base.with_suffix(".pdf")
        with pymupdf.open(pdf) as doc:
            assert len(doc) == 1
            p = doc[0]
            w, h = p.rect.width / 72, p.rect.height / 72
            assert abs(w - (7.05 if index == 0 else 3.45)) < 0.001
            words = page_check(p)
            all_text = " ".join(p.get_text().split())
            numbered = plate["label"] + ". " + plate["short_caption"]
            assert all_text.endswith(numbered), (plate["label"], all_text)
            assert all_text.count(plate["label"] + ".") == 1
            assert "Finding:" not in all_text and "Implication:" not in all_text
            assert plate["title"] not in all_text
            if index == 0:
                assert all(
                    name in all_text
                    for name in [
                        "SpatialNet",
                        "MCA-DCF-DS",
                        "PATSE",
                        "PhaseCoder",
                        "ArrayDPS",
                        "Beyond DER",
                    ]
                )
            if index == 3:
                assert "SI-SDR gain over mic 0 (dB)" in all_text
            assert p.get_drawings()
        svg = ET.parse(base.with_suffix(".svg")).getroot()
        assert not svg.findall(".//{*}image") and svg.findall(".//{*}path")
        with Image.open(base.with_suffix(".png")) as im:
            assert abs(im.width / w - 360) < 1 and abs(im.height / h - 360) < 1
        observations.append(
            {
                "plate": plate["label"],
                "width_in": round(w, 2),
                "height_in": round(h, 2),
                "words_checked": words,
                "pdf_svg_vector": True,
                "png_dpi": 360,
            }
        )
    with pymupdf.open(root / "review/main_figures.pdf") as book:
        assert len(book) == 5
        for p, plate in zip(book, plates[:5]):
            page_check(p)
            # The embedded Times cmap extracts the hyphen glyph as a soft hyphen.
            words = " ".join(p.get_text().replace("\u00ad", "-").split())
            assert words.endswith(plate["label"] + ". " + plate["short_caption"])
    report = {
        "verified_input_sha256_count": n,
        "bootstrap_seed": 20261123,
        "cluster_draws": 2000,
        "native_plate_checks": observations,
        "captioned_vector_pages": 5,
        "pdf_checks": [
            "Times New Roman embedded",
            "Word bounds inside media box",
            "No significant overlapping word boxes",
            "No raster images",
        ],
    }
    (root / "review/validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{n} source hashes, six print-size plots and five captioned vector pages verified.")


def compare_replay(root, replay):
    plates = json.loads((PACKAGE / "captions/plates.json").read_text())
    files = {p.relative_to(root) for p in (root / "data").glob("*.csv")}
    for plate in plates:
        files.update(Path(plate["path"]).with_suffix(ext) for ext in [".pdf", ".png", ".svg"])
    for item in [
        "captions/english.md",
        "review/publication_review.md",
        "review/main_figures.pdf",
        "review/print_proof.png",
        "review/grayscale_proof.png",
        "review/validation.json",
    ]:
        files.add(Path(item))
    rows = []
    for file in sorted(files):
        original = hashlib.sha256((root / file).read_bytes()).hexdigest()
        rebuilt = hashlib.sha256((replay / file).read_bytes()).hexdigest()
        assert original == rebuilt, file
        rows.append({"file": str(file), "sha256": original, "clean_replay_identical": True})
    pd.DataFrame(rows).to_csv(root / "review/replay_sha256.csv", index=False)
    print(f"{len(rows)} generated files match the clean replay byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PACKAGE)
    parser.add_argument(
        "--compare-to", type=Path, help="Compare against a separate regenerated output tree."
    )
    args = parser.parse_args()
    main(args.output.resolve())
    if args.compare_to:
        compare_replay(args.output.resolve(), args.compare_to.resolve())
