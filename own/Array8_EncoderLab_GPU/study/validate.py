"""Release checks for the three-system tables, case panels, PDF fonts and slide order."""

import hashlib
import csv
import json
import re
from collections import Counter
from xml.etree import ElementTree as ET
import pymupdf as pdf
from PIL import Image
from .names import NAMES
from .tables import table_data
from .render import F, D, ROOT, read


def check(text):
    banned = [
        "context tracker",
        "windowed id tracking",
        "native slots",
        "native context",
        "context reset",
        "phase-only model",
    ]
    assert not any(word in " ".join(text.lower().split()) for word in banned)


def verify_tables():
    rec, scores = table_data(read)
    with (F / "tables/table1_recordings.csv").open(encoding="utf-8-sig") as f:
        datasets = list(csv.DictReader(f))
    assert [q["Recording"] for q in datasets] == [q["session"] for q in rec]
    for q, row in zip(rec, datasets):
        assert row["Spk."] == q["ref_ids"]
        assert row["Ovl. (%)"] == f"{float(q['overlap_pct']):.2f}"
        if q["role"] == "supplement":
            assert row["Length"] == "00:48.02" and row["Reference"] == "Manual MLF"
            assert (q["uem_start"], q["uem_end"]) == ("271.98", "320.0")
            assert float(q["clock_auc_raw"]) > float(q["clock_auc_plus80"])
    with (F / "tables/table2_performance.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    assert len(rows) == len(scores) == 3 * len(rec)
    tex = (F / "tables/table2_performance.tex").read_text()
    bold = 0
    for i, r in enumerate(rec):
        s = r["session"]
        group = rows[3 * i : 3 * i + 3]
        assert all(s in row[0] for row in group)
        assert [row[1] for row in group] == list(NAMES.values())
        assert all(("†" in row[0]) == (int(r["ref_ids"] or 0) > 8) for row in group)
        values = [
            next(t for t in scores if t["session"] == s and t["system"] == k)
            for k in NAMES.values()
        ]
        for j, key in enumerate(["der", "miss", "fa", "confusion", "jer"], 2):
            col = [q[key] for q in values]
            assert all(row[j] == f"{float(v):.2f}" for row, v in zip(group, col))
            if all(col):
                bold += col.count(min(col, key=float))
    assert len(re.findall(r"\\textbf\{[0-9]", tex)) == bold
    return bold


def verify_architecture(out):
    """Check both path lengths and the recorded example used in all diagrams."""
    with (out / "layers.csv").open(encoding="utf-8-sig") as stream:
        observations = {
            (q["session"], q["phase"], q["layer"]): q["output"]
            for q in csv.DictReader(stream)
        }
    with (out / "shape_states.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            t = int(row["acoustic_length"])
            length = int(row["cache_before"]) + int(row["fifo_before"]) + 3
            tokens = 33 * int(row["channels"]) + 1
            expected = {
                "spatial.block01.query": f"1x{tokens}x4x256",
                "spatial.block05": f"1x{tokens}x256",
                "spatial.embedding": "1x256",
                "acoustic.block15": f"1x{t}x512",
                "context.final_norm": f"1x{length}x512",
                "asr.encoder_projector": "1x3x640",
            }
            for name, n in [("acoustic", t), ("context", length)]:
                expected.update(
                    {
                        name + ".conv": f"1x1536x{n}",
                        name + ".logits": f"1x{8 * n}x8",
                        name + ".activity": "1x24x8",
                    }
                )
            for layer, dims in expected.items():
                assert observations[row["session"], row["phase"], layer] == dims, (
                    row,
                    layer,
                )
    with (out / "OV20_session0/words.csv").open(encoding="utf-8-sig") as stream:
        return next(
            r
            for r in csv.DictReader(stream)
            if r["word"] == "wait" and r["emit_grid_s"] == "6.81"
        )


def main():
    out = D.parent
    names = list(NAMES.values())
    for f in [
        F / "README.md",
        ROOT / "README.md",
        ROOT / "REPORT.md",
        out / "REPORT.md",
        *F.glob("tables/*.tex"),
        *F.glob("tables/*.csv"),
    ]:
        check(f.read_text())
    for q in read("regression"):
        assert (
            q["word_id_diff"] == q["activity_diff_frames"] == q["asr_diff"] == "0"
            and q["transcript_labels_equal"] == "True"
        )
    for r in read("recordings"):
        meta = json.loads((out / r["session"] / "run.json").read_text())
        assert meta["protocol"] == "three_models_v3" and set(
            meta["tensor_sha256"]
        ) == set(NAMES) | {"acoustic_slots", "context_slots"}
    with (out / "isolated_verification.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 17 and all(
            float(q["max_absolute_difference"]) == 0 for q in rows
        )
    assert len(read("reproduction")) == 51 and len(read("regression")) == 3 * len(
        read("recordings")
    )
    assert all(
        abs(float(q["exact_decimal_der"]) - float(q["previous_decimal_der"])) < 1e-7
        for q in read("reproduction")
    )
    assert all(
        0 <= float(q["auc"]) <= 1 and 0 <= float(q["eer_pct"]) <= 100
        for q in read("dyads")
    )
    cases = read("cases")
    assert Counter(q["category"] for q in cases) == dict.fromkeys(
        [*NAMES, "complement", "failure"], 4
    )
    assert not any(q["dataset"] == "wolf" for q in cases)
    bold = verify_tables()
    example = verify_architecture(out)
    paths = [F / x for x in (F / "proofs/order.txt").read_text().splitlines()]
    assert len(paths) == 10
    assert len(pdf.open(F / "proofs/paper_width.pdf")) == len(paths)
    assert len((F / "proofs/slides.txt").read_text().splitlines()) == 15
    for path in paths:
        doc = pdf.open(path)
        page = doc[0]
        text = page.get_text()
        check(text)
        assert all(
            "TimesNewRoman" in row[3] and doc.extract_font(row[0])[-1]
            for row in page.get_fonts()
        )
        svg = path.with_suffix(".svg")
        tree = ET.parse(svg)
        check(" ".join(tree.getroot().itertext()))
        assert "Times New Roman" in svg.read_text()
        with Image.open(path.with_suffix(".png")) as png:
            assert min(png.info["dpi"]) >= 300
        if path.parent.name == "architecture":
            key = path.name.split("_")[0]
            assert NAMES[key] in text
            assert example[key] + " · " + example["word"] in " ".join(text.split())
            assert not page.get_images(), "Architecture artwork should remain vector"
        if path.parent.name == "modal_comparison":
            assert all(name in text for name in names), path
        if path.name.startswith(("04_", "05_")):
            panels = 3 if path.name.startswith("04") else 2
            assert text.count("Ground Truth") == panels
    roots = [
        ROOT / "study",
        ROOT / "tests",
        ROOT / "tools",
        ROOT / "encoder",
        ROOT / "decoder",
        ROOT / "preprocess",
        out,
        F,
    ]
    files = {
        p
        for base in roots
        for p in base.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and not p.name.startswith("wolf_")
        and not any(x.startswith(("wolf_", "previous_")) for x in p.parts)
        and "public_analysis" not in p.parts
        and "public" not in p.parts
    }
    files.update(
        ROOT / path
        for path in (
            "REPORT.md",
            "README.md",
            "main.py",
            "CHANGES.md",
            "licenses/SOURCES.md",
            "archive/README.md",
            ".gitignore",
            "pytest.ini",
        )
    )
    with (out / "release.sha256").open("w") as f:
        for p in sorted(files):
            if p.name == "release.sha256" or p.name == "validation.log":
                continue
            print(
                hashlib.sha256(p.read_bytes()).hexdigest(),
                "",
                p.relative_to(ROOT),
                file=f,
            )
    result = f"PASS   {len(read('recordings'))} original runs, {len(table_data(read)[0])} scored table entries, 3 models, 5 cases, {bold} minima, 10 PDFs, 10 editable SVGs, 10 PNGs, 15 slides.\n"
    (out / "validation.log").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
