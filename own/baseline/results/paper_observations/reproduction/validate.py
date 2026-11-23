"""Independent spot checks of the protected-capacity bound, sample draw, words and output media."""

import hashlib, subprocess, tempfile
from pathlib import Path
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
        Levenshtein.distance(
            v.reference.split(), str(v.hypothesis).split() if pd.notna(v.hypothesis) else []
        )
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
    for folder, n in [("figures_main", 7), ("figures_supplementary", 4)]:
        pdfs = sorted((OUT / folder).glob("*.pdf"))
        assert len(pdfs) == n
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
            assert "(a)" in text and "(b)" in text
            media.append(
                dict(
                    figure=pdf.stem,
                    width_inches=7.1,
                    pdf_sha256=sha(pdf),
                    svg_sha256=sha(svg),
                    png_sha256=sha(png),
                )
            )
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
