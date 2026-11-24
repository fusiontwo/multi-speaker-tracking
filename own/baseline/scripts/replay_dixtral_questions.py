"""Generate speaker-conditioned answers on both original NSF-QA far-field devices."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

from evaluation.io import digest
from evaluation.rebuild.dixtral_summaries import QA_REV, load_qa_model, read_cuts


def prompt_roster(cuts, flat, group):
    reference = defaultdict(dict)
    for q in json.loads(flat.read_text()):
        key = (q["speaker"], q["question"])
        if key in reference[q["session_id"]]:
            raise ValueError("Duplicate reference prompt")
        reference[q["session_id"]][key] = (q["category"], q["type"], q["answer"])
    if sum(map(len, reference.values())) != 7861 or len(reference) != 80:
        raise ValueError("Incomplete source question roster")
    prompts = {}
    for sid, cut in cuts.items():
        meeting = "_".join(sid.split("_")[1:3])
        device = {}
        for sp, items in cut["custom"]["speakers"].items():
            for q in items:
                if q["qa_category"] != "summary":
                    key = (sp, q["prompt"])
                    if key in device:
                        raise ValueError(f"Duplicate prompt in {sid}")
                    device[key] = (q["qa_category"], q["qa_type"], q["gt_answer"])
        if reference[meeting] != device:
            raise ValueError(f"Official questions and device cutset disagree for {sid}")
        prompts[sid] = [(sp, question, kind) for (sp, question), (_, kind, _) in sorted(device.items())
                        if group == "all" or (kind == "gender") == (group == "gender")]
    return prompts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["generate", "verify"])
    p.add_argument("cutset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--weights", type=Path, default=Path("checkpoints/dixtral_qa"))
    p.add_argument("--flat", type=Path, default=Path("data_external/nsf_qa/eval_qa_flat.json"))
    p.add_argument("--group", choices=["gender", "remaining", "all"], default="all")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.part < a.parts:
        p.error("Invalid recording partition")
    cuts = read_cuts(a.cutset)
    prompts = prompt_roster(cuts, a.flat, a.group)
    a.output.mkdir(parents=True, exist_ok=True)
    cfg = dict(cutset_sha256=digest(a.cutset), original_flat_sha256=digest(a.flat), group=a.group,
               checkpoint=QA_REV, weight_index=digest(a.weights / "model.safetensors.index.json"),
               generator="Author query_speaker, released external speaker activity and target; complete 16 kHz mono recording.",
               generator_sha256=digest("vendor/dixtral/demo/pipeline.py"), code_sha256=digest(__file__))
    ids = sorted(cuts)
    if a.action == "generate":
        import soundfile as sf
        import torch
        proc = load_qa_model(a.weights)
        torch.manual_seed(2026)
        ids = ids[a.part::a.parts]
    counts = Counter()
    rows = {}
    for sid in ids:
        dest = a.output / (sid + ".json")
        cut = cuts[sid]
        wav = Path(cut["recording"]["sources"][0]["source"])
        sha = digest(wav)
        if sha != cut["_expected_audio_sha256"]:
            raise ValueError(f"Incorrect source waveform in {sid}")
        expected = prompts[sid]
        if not dest.is_file() and a.action == "generate":
            audio, rate = sf.read(wav, dtype="float32")
            if rate != 16000 or audio.ndim != 1 or len(audio) != cut["recording"]["num_samples"] or cut["start"] != 0:
                raise ValueError(f"Invalid full-recording format in {sid}")
            activity = [dict(speaker=s["speaker"], start=s["start"], end=s["start"]+s["duration"])
                        for s in cut["supervisions"]]
            speakers = {s["speaker"] for s in activity}
            predictions = []
            start = time.monotonic()
            with torch.inference_mode():
                for sp, question, kind in expected:
                    if sp not in speakers:
                        raise ValueError(f"Missing target activity in {sid}")
                    answer = proc.query_speaker(audio, activity, sp, question)
                    predictions.append(dict(speaker=sp, question=question, type=kind, prediction=answer))
            temp = dest.with_suffix(".partial")
            temp.write_text(json.dumps(dict(recording=sid, config=cfg, input_sha256=sha, answers=predictions,
                                            seconds=time.monotonic()-start), indent=2)+"\n")
            temp.replace(dest)
        data = json.loads(dest.read_text())
        if (data["config"], data["recording"], data["input_sha256"]) != (cfg, sid, sha):
            raise ValueError(f"Stale output in {sid}")
        if [(x["speaker"],x["question"],x["type"]) for x in data["answers"]] != expected:
            raise ValueError(f"Incomplete predictions in {sid}")
        counts.update(x["type"] for x in data["answers"])
        rows[sid] = dict(sha256=digest(dest), answers=len(expected))
        print(sid, len(expected), flush=True)
    if a.action == "verify":
        expected_total = {"all":15722, "gender":884, "remaining":14838}[a.group]
        if sum(counts.values()) != expected_total or len(rows) != 160:
            raise ValueError("Incomplete output inventory")
        result = dict(config=cfg, meetings=80, recordings=len(rows), prompt_device_pairs=sum(counts.values()),
                      by_type=counts, output_files=rows, official_gemini_judgments=None)
        (a.output / "inventory.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
