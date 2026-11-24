"""Run the published Dixtral_QA summary prompt and score all original reference summaries."""

import argparse
import gzip
import json
from pathlib import Path
import time
from evaluation.io import digest

QA_REV = "83d1ee5"
COUNT = 160
NSF_ROSTER = (
    Path(__file__).resolve().parents[2] / "docs/rebuild/notsofar_sc_inputs.json"
)


def read_cuts(path):
    with gzip.open(path, "rt") as stream:
        cuts = [json.loads(line) for line in stream]
    ids = [c["recording"]["id"] for c in cuts]
    if len(ids) != COUNT or len(set(ids)) != COUNT:
        raise ValueError("Expected the complete original 160-device evaluation")
    official = {
        f"sdm_{r['meeting']}_{r['device']}": r
        for r in json.loads(NSF_ROSTER.read_text())["records"].values()
    }
    if set(ids) != set(official):
        raise ValueError(
            "Cutset device IDs differ from the original Microsoft test roster"
        )
    for sid, cut in zip(ids, cuts):
        if cut["recording"]["num_samples"] != official[sid]["frames"]:
            raise ValueError(f"Different recording length for {sid}")
        cut["_expected_audio_sha256"] = official[sid]["audio_sha256"]
    return dict(zip(ids, cuts))


def references(cut):
    rows = {}
    for speaker, items in cut["custom"]["speakers"].items():
        summaries = [x for x in items if x["qa_category"] == "summary"]
        if not summaries:
            continue
        if len(summaries) != 5 or len(set(x["prompt"] for x in summaries)) != 1:
            raise ValueError(f"Expected five references to one prompt for {speaker}")
        rows[speaker] = (summaries[0]["prompt"], [q["gt_answer"] for q in summaries])
    return rows


def load_qa_model(weights):
    import torch
    from baselines.dixtral.run import demo

    # Check the exact model files rather than trusting the output directory name.
    registry = json.loads(Path("docs/reproduction/checkpoint_files.json").read_text())
    reg = [
        v for v in registry["dixtral"] if Path(v["path"]).parent.name == "dixtral_qa"
    ]
    if not reg:
        raise ValueError("Missing Dixtral_QA checkpoint registry")
    for item in reg:
        if digest(weights / Path(item["path"]).name) != item["sha256"]:
            raise ValueError("Wrong QA checkpoint")
    proc = demo.DixtralDemoProcessor.__new__(demo.DixtralDemoProcessor)
    proc.device = torch.device("cuda")
    demo.DIXTRAL_MODEL = str(weights.resolve())
    proc._load_model()
    proc.model.to(proc.device).eval()
    return proc


def generate(cuts, ids, weights, output, cut_hash):
    import soundfile as sf
    import torch

    proc = load_qa_model(weights)
    output.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        cut = cuts[sid]
        dest = output / (sid + ".json")
        wav = Path(cut["recording"]["sources"][0]["source"])
        source_sha = digest(wav)
        if source_sha != cut["_expected_audio_sha256"]:
            raise ValueError("Waveform differs from the original Microsoft release")
        if dest.exists():
            row = json.loads(dest.read_text())
            if (
                row["cutset_sha256"],
                row["source_sha256"],
                row["checkpoint_prefix"],
            ) != (cut_hash, source_sha, QA_REV):
                raise ValueError("Saved output uses different data or checkpoint")
            continue
        audio, rate = sf.read(wav, dtype="float32")
        if (
            rate != 16000
            or audio.ndim != 1
            or cut["start"] != 0
            or abs(len(audio) / rate - cut["duration"]) > 1 / rate
        ):
            raise ValueError("Expected one complete mono 16 kHz far-field meeting")
        activity = [
            dict(speaker=s["speaker"], start=s["start"], end=s["start"] + s["duration"])
            for s in cut["supervisions"]
        ]
        responses = {}
        start = time.perf_counter()
        with torch.inference_mode():
            for sp, (prompt, _) in sorted(references(cut).items()):
                responses[sp] = proc.query_speaker(audio, activity, sp, prompt)
        torch.cuda.synchronize()
        row = dict(
            recording=sid,
            cutset_sha256=cut_hash,
            source_sha256=source_sha,
            checkpoint_prefix=QA_REV,
            seconds=time.perf_counter() - start,
            device="cuda",
            conditioning="oracle SDM target and released supervision activity",
            generator="release query_speaker, greedy, one generation per identical prompt with five references",
            responses=responses,
        )
        temp = dest.with_suffix(".partial")
        temp.write_text(json.dumps(row, indent=1) + "\n")
        temp.replace(dest)


def checked_rouge_l(scorer, tokenizer, prediction, references):
    from math import isclose
    from rapidfuzz.distance import LCSseq

    words = tokenizer.tokenize(prediction)
    scores = []
    for reference in references:
        tokens = tokenizer.tokenize(reference)
        official = scorer.score(reference, prediction)["rougeL"].fmeasure
        length = len(tokens) + len(words)
        independent = 2 * LCSseq.similarity(tokens, words) / length if length else 0.0
        if not isclose(official, independent, abs_tol=1e-12):
            raise ValueError(
                "Independent longest common subsequence disagrees with ROUGE-L"
            )
        scores.append(official)
    return max(scores)


def score(cuts, predictions, cut_hash):
    from rouge_score import rouge_scorer, tokenizers

    if {p.stem for p in predictions.glob("*.json")} != set(cuts):
        raise ValueError("Missing or unexpected recording")
    means = {}
    pairs = 0
    rows = {}
    variants = []
    for key, stem in (("plain", False), ("porter", True)):
        tokenizer = tokenizers.DefaultTokenizer(use_stemmer=stem)
        variants.append(
            (key, rouge_scorer.RougeScorer(["rougeL"], tokenizer=tokenizer), tokenizer)
        )
    for sid, cut in cuts.items():
        p = predictions / (sid + ".json")
        hyp = json.loads(p.read_text())
        gold = references(cut)
        wav = Path(cut["recording"]["sources"][0]["source"])
        if (
            set(hyp["responses"]) != set(gold)
            or hyp["source_sha256"] != cut["_expected_audio_sha256"]
            or hyp["source_sha256"] != digest(wav)
            or hyp["cutset_sha256"] != cut_hash
            or hyp["checkpoint_prefix"] != QA_REV
        ):
            raise ValueError(
                f"Changed or incomplete checkpoint, capture, or output for {sid}"
            )
        part = {key: [] for key, _, _ in variants}
        for speaker, (_, refs) in gold.items():
            for key, scorer, tokenizer in variants:
                result = checked_rouge_l(
                    scorer, tokenizer, hyp["responses"][speaker], refs
                )
                part[key].append(result)
                means[key] = means.get(key, 0.0) + result
            pairs += 1
        rows[sid] = dict(
            prediction_sha256=digest(p),
            speaker_device_pairs=len(gold),
            sum_max_f1={k: sum(v) for k, v in part.items()},
        )
    if pairs != 758:
        raise ValueError("Expected all 379 meeting-speaker targets on two devices")
    return dict(
        complete=True,
        independent_check="RapidFuzz token-level LCS F1 and rouge-score agree for every reference in both tokenizations",
        metric="mean over speaker-device targets of the maximum ROUGE-L F1 over five official references",
        pairs=pairs,
        devices=len(rows),
        meetings=80,
        rougeL={k: v / pairs for k, v in means.items()},
        conditions="released QA checkpoint, oracle target and ground-truth SDM activity, fixed demo prompt path",
        original_score=0.414,
        stemming_and_exact_paper_decoder_unconfirmed=True,
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["generate", "score"])
    p.add_argument("cutset", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--weights", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    cuts = read_cuts(a.cutset)
    sha = digest(a.cutset)
    if a.action == "generate":
        if not a.weights:
            p.error("Give the QA checkpoint directory")
        generate(cuts, a.ids or sorted(cuts), a.weights, a.predictions, sha)
    else:
        if not a.output:
            p.error("Specify output")
        report = score(cuts, a.predictions, sha)
        with a.output.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
