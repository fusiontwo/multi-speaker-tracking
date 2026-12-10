"""Check support, enrollment chronology, intervention pairing, model receipts and PDF fonts."""

import argparse
import hashlib
import itertools
import json
import subprocess
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from language import RESULTS, CONDITIONS, profile_for, history_for, rows
from controls import ANGLES, SIRS, DURATIONS, paired_crop, stems, mix
from manifest import HERE, FS, OUT, OWN, PROPOSAL


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(final):
    flow = {r["meeting"]: r for r in rows("meetings")}
    truth = {r["uid"]: r for r in rows("scoring_key")}
    target = rows("targets")
    en = rows("enrollment")
    hist = rows("oracle_history")
    rec = rows("recordings")
    assert len(truth) == len(set(r["uid"] for r in target)) == len(target)
    assert len(flow) == 237 and len({r["transcript_sha256"] for r in flow.values()}) == len(flow)
    by_meet = {r["meeting"]: r for r in rec}
    counts = Counter()
    for m, r in by_meet.items():
        assert r["available"] and all(Path(p).is_file() for p in r["channels"])
        e = [t for t in en if t["meeting"] == m]
        turns = [t for t in hist if t["meeting"] == m]
        examples = {t["uid"] for t in e}
        minimum = 0.75 if flow[m]["protocol"] == "flex" else 2.0
        assert (
            len(e) == len(examples) == flow[m]["roster"] * 5
            and min(t["hi"] - t["lo"] for t in e) >= minimum * FS
        )
        assert all(len(q) == 5 for q in profile_for(e).values())
        for clip in e:
            assert not any(
                t["speaker"] != clip["speaker"] and t["lo"] < clip["hi"] and t["hi"] > clip["lo"]
                for t in turns
            )
        for t in (x for x in target if x["meeting"] == m):
            assert t["uid"] not in examples and t["lo"] >= max(v["hi"] for v in e)
            h = history_for(t, turns, "ordered10")
            sh = history_for(t, turns, "shuffled10")
            assert all(a["hi"] <= t["lo"] for a in h) and {a["uid"] for a in h} == {a["uid"] for a in sh}
            if len(h) > 1:
                assert h != sh
            assert t["candidates"] == list(profile_for(e)) and set(truth[t["uid"]]["active"]) <= set(
                t["candidates"]
            )
            counts[t["role"]] += 1
        if r["role"] == "test":
            assert flow[m]["prior"] == "outside_A_B_C" and flow[m]["split"] == "eval_set"
            assert not flow[m]["prior_baseline"] and not flow[m]["first_pass"]
    pairs = rows("pairs")
    speakers = {}
    dryfiles = set()
    for split, n in [("train", 120), ("dev", 32), ("test", 200)]:
        ps = [r for r in pairs if r["split"] == split]
        assert len(ps) == n
        assert len({tuple(sorted((r["weak"], r["strong"]))) for r in ps}) == n
        speakers[split] = set(s for r in ps for s in r["candidates"])
        for p in ps:
            assert len(set(p["candidates"])) == 4 and set(p["enrollment"].values()).isdisjoint(p["files"])
            assert dryfiles.isdisjoint(p["files"])
            dryfiles.update(p["files"])
    assert not any(speakers[a] & speakers[b] for a, b in itertools.combinations(speakers, 2))
    cond = rows("spatial_conditions")
    assert len(cond) == len(pairs) * 30
    assert len({(r["pair"], r["angle"], r["sir"]) for r in cond}) == len(cond)
    assert max(abs(r["actual_sir"] - r["sir"]) for r in cond) < 1e-4
    for p in pairs[::29]:
        data = stems(p)
        a, _ = paired_crop(p)
        assert np.array_equal(mix(data, 30, -6)[0], mix(data, 30, -6, 2, a)[0])
    # Preserve an explicit fixed-geometry manifest for acoustic interventions including realized crop SIR.
    acoustic = []
    for p in pairs:
        if p["split"] == "train":
            continue
        a, occ = paired_crop(p)
        data = stems(p)
        for sec, sir in itertools.product(DURATIONS, SIRS):
            _, g, real = mix(data, 30, sir, sec, a)
            acoustic.append(
                dict(
                    pair=p["pair"],
                    split=p["split"],
                    duration=sec,
                    sir=sir,
                    actual_sir=real,
                    gain=g,
                    anchor=a,
                    coactive_fraction=occ[sec],
                    angle=30,
                    channel=0,
                )
            )
    pd.DataFrame(acoustic).to_csv(OUT / "acoustic_conditions.csv", index=False)
    weights = {
        "Qwen3-30B": next((PROPOSAL / "llm-only/comparison-30b/checkpoint").glob("*30B*.gguf")),
        "Qwen3.6-35B": next((HERE / "assets").glob("*35B*.gguf")),
        "Tuned Qwen adapter": RESULTS / "qwen4b-attribution.pt",
        "Neural-SRP": HERE / "assets/neural_srp/checkpoints/neural-srp-multi.bin",
        "PhaseCoder head": RESULTS / "phase-head.pt",
        "Neural-SRP head": RESULTS / "neural-adapted-head.pt",
        "ECAPA": PROPOSAL / "acoustic-only/checkpoint/embedding_model.ckpt",
        "ResNet293": HERE / "assets/resnet293.pt",
        "ERes2NetV2": HERE / "assets/eres2netv2.ckpt",
        "WavLM-Large-SV": HERE / "assets/wavlm_large_finetune.pth",
        "DiariZen": OWN / "baseline/.artifacts/models/diarizen-v2/pytorch_model.bin",
    }
    weights.update({p.name: p for p in (PROPOSAL / "llm-only/checkpoint").glob("*.safetensors")})
    weights.update(
        {
            "WavLM base": Path.home() / ".cache/torch/hub/checkpoints/WavLM-Large.pt",
            "DiariZen speaker embedding": OWN / "baseline/.artifacts/models/embedding/pytorch_model.bin",
            "Whisper ASR": Path.home()
            / ".cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf/model.bin",
        }
    )
    phase = OWN / "baseline/.artifacts/src/phasecoder"
    weights.update(
        {
            f"PhaseCoder/{p.relative_to(phase)}": p
            for p in (phase / "checkpoints/v1").rglob("*")
            if p.is_file()
        }
    )
    (RESULTS / "checkpoints.json").write_text(
        json.dumps({k: {"path": str(p), "sha256": sha(p)} for k, p in weights.items()}, indent=2) + "\n"
    )
    if final:
        expected = {t["uid"] for t in target if t["role"] in ("dev", "test")}
        primary_meetings = {r["meeting"] for r in rec if r["role"] in ("dev","test")}
        required_asr = {(r["uid"],r["lo"],r["hi"]) for r in en+hist if r["meeting"] in primary_meetings}
        asr = list(map(json.loads,(RESULTS/"asr.jsonl").open()))
        assert {(r["uid"],r["lo"],r["hi"]) for r in asr} == required_asr
        assert len(asr) == len(required_asr)
        active = pd.read_json(RESULTS/"active-set-predictions.jsonl",lines=True)
        assert all(set(g.uid)==expected and len(g)==len(expected) for _,g in active.groupby("model"))
        selection=json.loads((RESULTS/"selection.json").read_text())
        original=json.loads((RESULTS/"initial-cohort/selection.json").read_text())
        assert all(selection[key]==value for key,value in original.items())
        for p in RESULTS.glob("*-meeting.jsonl"):
            r = [v for v in map(json.loads, p.open()) if v.get("kind", "meeting") == "meeting"]
            assert len(r) == len(expected) and {v["uid"] for v in r} == expected, p
        reference_inputs = None
        for m in ["qwen30b", "qwen35b", "tuned4b"]:
            r = list(map(json.loads, (RESULTS / f"language-{m}-ref-oracle.jsonl").open()))
            assert len(r) == len(expected) * len(CONDITIONS)
            assert {(v["uid"], v["condition"]) for v in r} == set(
                itertools.product(expected, CONDITIONS)
            ), m
            inputs = {(v["uid"], v["condition"]): v["prompt_sha256"] for v in r}
            if reference_inputs is not None:
                assert inputs == reference_inputs, m
            reference_inputs = inputs
        for text, history in [("ref", "predicted"), ("asr", "oracle"), ("asr", "predicted")]:
            path = RESULTS / f"language-tuned4b-{text}-{history}.jsonl"
            r = [v for v in map(json.loads, path.open()) if v["target"]]
            assert len(r) == len(expected) and {v["uid"] for v in r} == expected, path
        spatial_keys = {
            (p["pair"], a, s)
            for p in pairs
            if p["split"] == "test"
            for a, s in itertools.product(ANGLES, SIRS)
        }
        for name in ("neural", "neural-adapted", "phase", "classical"):
            path = RESULTS / f"spatial-{name}.jsonl"
            r = [v for v in map(json.loads, path.open()) if v["split"] == "test"]
            for model in {v["model"] for v in r}:
                keys = [(v["pair"], v["angle"], v["sir"]) for v in r if v["model"] == model]
                assert len(keys) == len(spatial_keys) and set(keys) == spatial_keys, model
        for p in RESULTS.glob("acoustic-*-interference.jsonl"):
            r = [v for v in map(json.loads, p.open()) if v["split"] == "test" and isinstance(v["sir"], int)]
            assert len(r) == 5000 and len({(v["pair"], v["duration"], v["sir"]) for v in r}) == 5000, p
            assert all(v["coactive_fraction"] >= 0.5 for v in r)
        pdfs = sorted((HERE / "figures").glob("*.pdf"))
        assert len(pdfs) == 3
        for p in pdfs:
            fonts = subprocess.check_output(["pdffonts", str(p)], text=True).splitlines()[2:]
            assert fonts and all("TimesNewRoman" in f and f.split()[-5] == "yes" for f in fonts), fonts
    hashes = {p.name: sha(p) for p in OUT.iterdir() if p.suffix in [".jsonl", ".csv"]}
    (OUT / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())))
    print(dict(counts), len(acoustic), "acoustic conditions including development; verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    main(ap.parse_args().final)
