"""Score the ASR-only Dixtral checkpoint on registered AMI test recordings."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
from evaluation.io import digest
from evaluation.rebuild.benchmark import registered_ids
from meeteval.wer.wer.cp import cp_word_error_rate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("supervisions", "predictions", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--allow-subset", action="store_true")
    a = p.parse_args()
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "vendor/ts_asr_whisper/src")
    )
    from txt_norm import get_text_norm

    norm = get_text_norm("whisper_nsf")
    refs = defaultdict(lambda: defaultdict(list))
    with gzip.open(a.supervisions, "rt") as source:
        for line in source:
            seg = json.loads(line)
            refs[seg["recording_id"]][seg["speaker"]].append(
                (seg["start"], norm(seg["text"]))
            )
    expected = registered_ids("ami")
    files = {f.stem: f for f in a.predictions.glob("*.json")}
    if (
        set(refs) != expected
        or not files
        or set(files) - expected
        or (set(files) != expected and not a.allow_subset)
    ):
        raise ValueError(f"Invalid cohort: missing={sorted(expected - files.keys())}")
    rows = {}
    for sid, file in sorted(files.items()):
        pred = json.loads(file.read_text())
        if (
            pred["model"] != "BUT-FIT/Dixtral"
            or pred["conditioning"] != "estimated masks and estimated pause boundaries"
        ):
            raise ValueError(f"Unexpected model or conditioning for {sid}")
        gold = {
            s: " ".join(t for _, t in sorted(parts)) for s, parts in refs[sid].items()
        }
        hyp = {s: norm(t) for s, t in pred["streams"].items()}
        cp = cp_word_error_rate(gold, hyp, reference_sort=False, hypothesis_sort=False)
        rows[sid] = dict(
            errors=cp.errors,
            words=cp.length,
            insertions=cp.insertions,
            deletions=cp.deletions,
            substitutions=cp.substitutions,
            prediction_sha256=digest(file),
            activity_sha256=pred["activity_sha256"],
        )
    errors = sum(x["errors"] for x in rows.values())
    words = sum(x["words"] for x in rows.values())
    out = dict(
        complete=set(files) == expected,
        missing=sorted(expected - files.keys()),
        errors=errors,
        words=words,
        cpwer=errors / words,
        meetings=rows,
        reference_sha256=digest(a.supervisions),
        reference="author AMI SDM test supervisions, per-utterance whisper_nsf; normalized per-hypothesis speaker stream",
    )
    with a.output.open("x") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
