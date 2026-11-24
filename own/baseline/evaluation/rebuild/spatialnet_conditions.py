"""Re-score the 10,000-update model by original LibriCSS utterance overlap condition."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from evaluation.io import digest
from evaluation.rebuild.benchmark import registered_ids


def summarize(inputs, raw, frozen, lock, milestone=None):
    transcript = {
        r["utterance_id"]: r for r in map(json.loads, inputs.read_text().splitlines())
    }
    original = {
        r["utterance_id"]: r["hypothesis"]
        for r in map(json.loads, raw.read_text().splitlines())
    }
    index = json.loads(lock.read_text())
    hashes = index["batch_files"]
    weight = "c8171efb401ba7e7f436bb48d392921a28e8bd41c6c8a3ef5fd8178838a50c8c"
    if milestone is not None:
        proof = json.loads(milestone.read_text())
        weight = proof["checkpoint_sha256"]
        if digest(milestone) != index["milestone_sha256"] or digest(proof["checkpoint"]) != weight:
            raise ValueError("Changed training milestone or checkpoint")
    expected_sessions = {s for s in registered_ids("libricss") if "_session0_" not in s}
    sessions, seen = set(), set()
    groups = defaultdict(
        lambda: dict(
            words=0, utterances=0, raw_errors=0, energy_errors=0, oracle_errors=0
        )
    )
    for name, sha in hashes.items():
        path = frozen / name
        if digest(path) != sha:
            raise ValueError(f"Changed ASR batch {path}")
        batch = json.loads(path.read_text())
        if batch["key"]["weight"] != weight:
            raise ValueError("Wrong SpatialNet weight")
        for row in batch["rows"]:
            uid = row["uid"]
            sid = uid.rsplit("_utterance_", 1)[0]
            sessions.add(sid)
            if uid in seen or transcript[uid]["audio_sha256"] != row["source_sha256"]:
                raise ValueError(f"Duplicate or changed utterance {uid}")
            seen.add(uid)
            prefix = sid.split("_session")[0]
            ref = transcript[uid]["reference"]
            errors = [Levenshtein.distance(ref, h) for h in row["hypotheses"]]
            slot = max(range(len(row["energy"])), key=row["energy"].__getitem__)
            if slot != row["slot"]:
                raise ValueError(f"Changed energy selector {uid}")
            group = groups[prefix]
            group["words"] += len(ref)
            group["utterances"] += 1
            group["raw_errors"] += Levenshtein.distance(ref, original[uid])
            group["energy_errors"] += errors[slot]
            group["oracle_errors"] += min(errors)
    if (
        seen != transcript.keys()
        or seen != original.keys()
        or sessions != expected_sessions
        or len(sessions) != 54
    ):
        raise ValueError("Incomplete LibriCSS test utterance coverage")
    for row in groups.values():
        for name in ("raw", "energy", "oracle"):
            row[name + "_WER"] = row[name + "_errors"] / row["words"]
    return dict(
        complete=True,
        checkpoint_sha256=weight,
        sessions=sorted(sessions),
        utterances=len(seen),
        conditions=groups,
        ordinary_selector="larger energy of two estimated streams in release utterance window",
        oracle_selector="minimum word errors, uses reference transcript; evaluation-only",
        protocol="Author utterance boundaries, sessions 1–9; local trained model, native BLSTM/Kaldi ASR.",
        batch_manifest_sha256=digest(lock),
        inputs_sha256=digest(inputs),
        raw_asr_sha256=digest(raw),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "raw", "frozen", "lock", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--milestone", type=Path)
    a = parser.parse_args()
    report = summarize(a.inputs, a.raw, a.frozen, a.lock, a.milestone)
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2)
