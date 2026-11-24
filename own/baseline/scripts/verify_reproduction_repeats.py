"""Compare independent AMI predictions against the frozen session roster and decoder contracts."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.io import digest
from evaluation.rebuild.benchmark import registered_ids

RUNS = {
    "community1": ("ami_community1", "community1"),
    "clean_community1": ("ami_community1", "clean_community1"),
    "diarizen_v1": ("ami_diarizen_v1", "diarizen_v1"),
    "diarizen_v2": ("ami_diarizen", "diarizen_v2"),
    "dicow_turbo": ("ami_dicow_turbo", "dicow_turbo"),
}


def prediction_hash(record, fields):
    payload = json.dumps(
        [record[key] for key in fields], ensure_ascii=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def compare(archive, independent, variant, equivalent_audio):
    paths = {p.stem: p for p in independent.glob("*.json")}
    roster = registered_ids("ami")
    if unexpected := paths.keys() - roster:
        raise ValueError(f"Unregistered sessions: {sorted(unexpected)}")
    rows = {}
    for sid, file in sorted(paths.items()):
        original = archive / (sid + ".json")
        old, new = (json.loads(p.read_text()) for p in (original, file))
        if variant == "dicow_turbo":
            # Older receipts stored the literal tokenizer output under streams.
            # Time-marked output is the source actually scored for the paper claim.
            for rec in (old, new):
                rec.setdefault("tokenizer_streams", rec["streams"])
        fields = (
            [
                "timed_streams",
                "tokenizer_streams",
                "source_sha256",
                "mask_sha256",
                "model_sha256",
                "decoder",
                "num_beams",
                "ctc_weight",
                "target_batch",
                "mask_precision",
                "dtype",
            ]
            if variant == "dicow_turbo"
            else ["segments", "input_seconds"]
        )
        same = {k: old[k] == new[k] for k in fields}
        if variant != "dicow_turbo":
            allowed = equivalent_audio[sid]
            same["audio"] = (
                old["audio_sha256"] in allowed and new["audio_sha256"] in allowed
            )

        rows[sid] = dict(
            archive_sha256=digest(original),
            repeat_sha256=digest(file),
            archive_prediction_sha256=prediction_hash(old, fields),
            repeat_prediction_sha256=prediction_hash(new, fields),
            matches=same,
        )
    return dict(
        complete=roster == paths.keys(),
        expected=len(roster),
        observed=len(rows),
        exact=sum(all(x["matches"].values()) for x in rows.values()),
        missing=sorted(roster - paths.keys()),
        sessions=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path, default=Path("results/rebuild"))
    p.add_argument("--repeat", type=Path, default=Path("results/reproduction/track_a"))
    p.add_argument("--require-complete", action="store_true")
    a = p.parse_args()
    ami = json.loads(Path("docs/rebuild/ami_sdm.json").read_text())
    pcm = json.loads((a.repeat / "ami_pcm_comparison.json").read_text())
    allowed = {}
    for r in ami:
        name = r["session"]
        proof = pcm[name]
        if (
            not proof["samples_equal"]
            or proof["primary_container"] != r["original_sha256"]
        ):
            raise ValueError("Missing PCM equivalence for " + name)
        allowed[name] = {
            r["local_sha256"],
            r["original_sha256"],
            proof["repeat_container"],
        }
    result = {
        key: compare(a.archive / old, a.repeat / new, key, allowed)
        for key, (old, new) in RUNS.items()
    }
    a.output.write_text(json.dumps(result, indent=1) + "\n")
    if a.require_complete and any(
        not d["complete"] or d["exact"] != d["expected"] for d in result.values()
    ):
        raise SystemExit(
            "Independent output missing or different; examine per-session report"
        )


if __name__ == "__main__":
    main()
