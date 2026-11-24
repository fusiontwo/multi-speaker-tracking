"""Score speaker-conditioned content QA with the released NSF-QA test questions."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import resource
import time

import soundfile as sf
import torch
from baselines.dixtral.run import demo


def polarity(value):
    match = re.match(r"^\s*(yes|no)\b", value, re.I)
    return match.group(1).lower() if match else None


def select(annotations, roster):
    ids = sorted({r["session"] for r in roster})
    choices = defaultdict(list)
    for r in annotations:
        if r["type"] == "yes_no" and r["category"] == "content":
            choices[(r["session_id"], polarity(r["answer"]))].append(r)
    rows = []
    for i, sid in enumerate(ids[::5]):
        key = "no" if i % 2 else "yes"
        rows.append(
            min(
                choices[(sid, key)],
                key=lambda r: hashlib.sha256(r["question"].encode()).digest(),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "qa", "manifest", "roster", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--only", help="Independently repeat one named meeting")
    p.add_argument(
        "--question-only",
        action="store_true",
        help="Give the same decoder only the literal published question",
    )
    p.add_argument(
        "--estimated-activity",
        type=Path,
        help="Directory of ch0 predictions. Uses oracle identity correspondence only.",
    )
    p.add_argument(
        "--reference-transcript-only",
        action="store_true",
        help="Oracle target transcript and the question, without audio or a speaker mask",
    )
    a = p.parse_args()
    if (
        sum(
            map(
                bool,
                (a.question_only, a.estimated_activity, a.reference_transcript_only),
            )
        )
        > 1
    ):
        p.error("Text-only and estimated-activity arms require separate runs")
    data = a.qa.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "3c5361e7859ed78e0c185be4913d0d6369305711124c198f96de5d35db5ef2da"
    ):
        raise ValueError("Expected the pinned official NSF-QA evaluation annotation")
    questions = select(json.loads(data), json.loads(a.roster.read_text()))
    ids = {r["session_id"] for r in questions}
    sessions = {
        r["session"]: r
        for r in map(json.loads, a.manifest.open())
        if r["dataset"] == "notsofar" and r["split"] == "test" and r["session"] in ids
    }
    if a.only and a.only not in ids:
        p.error("Meeting must be in the registered cohort")
    if len(sessions) != 16:
        raise ValueError("Expected sixteen test meetings")
    a.output.mkdir(parents=True, exist_ok=True)
    proc = demo.DixtralDemoProcessor.__new__(demo.DixtralDemoProcessor)
    proc.device = torch.device(a.device)
    demo.DIXTRAL_MODEL = str(a.weights.resolve())
    proc._load_model()
    proc.model.to(proc.device)
    for q in questions:
        sid = q["session_id"]
        if a.only and sid != a.only:
            continue
        path = a.output / (sid + ".json")
        if path.exists():
            continue
        if a.question_only or a.reference_transcript_only:
            prompt = q["question"]
            if a.reference_transcript_only:
                turns = sorted(
                    (
                        t
                        for t in sessions[sid]["utterances"]
                        if t["speaker"] == q["speaker"]
                    ),
                    key=lambda t: t["start"],
                )
                if not turns:
                    raise ValueError("Missing target transcript")
                prompt = (
                    "Target speaker transcript:\n"
                    + " ".join(t["text"] for t in turns)
                    + "\n\n"
                    + prompt
                )
            chat = [[{"role": "user", "content": [{"type": "text", "text": prompt}]}]]
            start = time.perf_counter()
            tokens = proc.processor.apply_chat_template(chat)
            inputs = {
                k: v.to(proc.device) if isinstance(v, torch.Tensor) else v
                for k, v in tokens.items()
            }
            with torch.inference_mode():
                generated = proc.model.generate(**inputs, max_new_tokens=512)
            answer = proc.processor.tokenizer.decode(
                generated[0, inputs["input_ids"].shape[1] :].tolist(),
                skip_special_tokens=True,
            ).strip()
            row = dict(
                session=sid,
                condition="oracle_target_transcript_only"
                if a.reference_transcript_only
                else "question_only",
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                question=q["question"],
                reference=polarity(q["answer"]),
                text=answer,
                polarity=polarity(answer),
                seconds=time.perf_counter() - start,
            )
            temp = path.with_suffix(".partial")
            temp.write_text(json.dumps(row))
            temp.replace(path)
            print(sid, row["polarity"], flush=True)
            continue
        source = sessions[sid]
        file = next(r for r in source["recordings"] if r["recording"] == "mc_plaza_0")[
            "audio_paths"
        ][0]
        x, rate = sf.read(file, dtype="float32")
        assert rate == 16000 and x.ndim == 1
        segments = source["utterances"]
        people = sorted({r["speaker"] for r in segments})
        target = q["speaker"]
        distractor = people[(people.index(target) + 1) % len(people)]
        out = {}
        arms = [("oracle_target", target), ("other_speaker", distractor)]
        provenance = {"activity": "reference"}
        if a.estimated_activity:
            from evaluation.metrics import diarization

            prediction = a.estimated_activity / (sid + "_ch0.json")
            mask = json.loads(prediction.read_text())
            if (
                hashlib.sha256(Path(file).read_bytes()).hexdigest()
                != mask["audio_sha256"]
            ):
                raise ValueError(f"Activity computed on different input: {sid}")
            mapping = diarization(
                segments, mask["segments"], source["uem"] or [[0, len(x) / rate]]
            )["mapping"]
            inverse = {ref: hyp for hyp, ref in mapping.items()}
            segments = mask["segments"]
            arms = [("estimated_activity_oracle_identity", inverse.get(target))]
            provenance = {
                "activity": "estimated",
                "identity": "reference overlap assignment",
                "mask_sha256": hashlib.sha256(prediction.read_bytes()).hexdigest(),
            }
        for name, speaker in arms:
            if speaker is None:
                out[name] = dict(
                    text="",
                    polarity=None,
                    seconds=0,
                    speaker=None,
                    reason="unmatched target",
                )
                continue
            start = time.perf_counter()
            answer = proc.query_speaker(x, segments, speaker, q["question"])
            out[name] = dict(
                text=answer,
                polarity=polarity(answer),
                seconds=time.perf_counter() - start,
                speaker=speaker,
            )
        row = dict(
            session=sid,
            input_seconds=len(x) / rate,
            device=a.device,
            question=q["question"],
            reference=polarity(q["answer"]),
            outputs=out,
            conditioning=provenance,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(row))
        tmp.replace(path)
        print(sid, {k: v["polarity"] for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
