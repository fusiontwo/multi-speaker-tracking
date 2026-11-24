"""Run/resume all 60 LibriCSS recordings with seven-channel time-initialized GSS and ESPnet."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from evaluation.io import digest
from evaluation.rebuild.benchmark import registered_ids


def independent_counts(transcript, segments):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from rapidfuzz.distance import Levenshtein

    reference = defaultdict(list)
    with transcript.open() as stream:
        for row in sorted(
            csv.DictReader(stream, delimiter="\t"), key=lambda r: float(r["start_time"])
        ):
            reference[row["speaker"]].extend(row["transcription"].upper().split())
    hypothesis = defaultdict(list)
    for row in sorted(segments, key=lambda r: r["start"]):
        hypothesis[row["speaker"]].extend(row["text"].upper().split())
    ar, ah = list(reference.values()), list(hypothesis.values())
    n = max(len(ar), len(ah))
    ar += [[] for _ in range(n - len(ar))]
    ah += [[] for _ in range(n - len(ah))]
    edit = np.array(
        [[Levenshtein.distance(a, b) for b in ah] for a in ar], dtype=np.int64
    )
    i, j = linear_sum_assignment(edit)
    # Dropping both order and speaker identity can only reduce the edit cost.
    # Each substitution repairs at most one missing and one surplus token.
    ref_bag = Counter(word for stream in ar for word in stream)
    hyp_bag = Counter(word for stream in ah for word in stream)
    missing = sum((ref_bag - hyp_bag).values())
    surplus = sum((hyp_bag - ref_bag).values())
    errors = int(edit[i, j].sum())
    lower_bound = max(missing, surplus)
    if lower_bound > errors:
        raise ValueError("Lexical lower bound exceeds the optimal speaker assignment cost")
    return sum(map(len, ar)), errors, lower_bound


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("gss", "asr", "score"))
    p.add_argument("manifest", type=Path)
    p.add_argument("activity", type=Path)
    p.add_argument("gss", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--recognition-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--beamformer", choices=("segment", "switching"), default="segment")
    p.add_argument("--initialization", choices=("time", "estimated-tf"), default="time")
    p.add_argument("--activity-framing", choices=("center","upstream-majority"), default="center")
    p.add_argument("--session", help="Prepare one registered recording; corpus scoring always requires all sixty")
    a = p.parse_args()
    ids = registered_ids("libricss")
    if len(ids) != 60 or a.workers < 1:
        p.error("Expected a complete LibriCSS registration and positive workers")
    if a.stage == "score" and not a.output:
        p.error("Supply --output for scoring")
    if a.session and (a.stage == "score" or a.session not in ids):
        p.error("A single registered recording may be requested only for inference")
    if a.stage == "asr" and not (a.archive and a.cache):
        p.error("Supply --archive and --cache for recognition")
    a.gss.mkdir(parents=True, exist_ok=True)
    a.predictions.mkdir(parents=True, exist_ok=True)
    capture = {
        r["session"]: Path(r["recordings"][0]["audio_paths"][0])
        for r in map(json.loads, a.manifest.read_text().splitlines())
        if r["dataset"] == "libricss"
    }
    if set(capture) != ids:
        raise ValueError("Official LibriCSS input roster differs")

    def process(sid):
        work = a.gss / sid
        receipt = work / "receipt.json"
        dest = a.predictions / (sid + ".json")
        if a.stage == "gss" and not receipt.is_file():
            with tempfile.TemporaryDirectory(dir=a.gss) as tmp:
                stage = Path(tmp) / "separation"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "evaluation.rebuild.libricss_gss",
                        str(a.manifest),
                        str(a.activity),
                        sid,
                        str(stage),
                        "--beamformer",
                        a.beamformer,
                        "--initialization",
                        a.initialization,
                        "--activity-framing",
                        a.activity_framing,
                    ],
                    check=True,
                )
                stage.rename(work)
        r = json.loads(receipt.read_text())
        if (
            r.get("beamformer", "segment") != a.beamformer
            or r.get("initialization", "time") != a.initialization
            or r.get("activity_framing", "center") != a.activity_framing
            or r["session"] != sid
            or r["audio_sha256"] != digest(capture[sid])
            or r["mask_sha256"]
            != digest(a.activity / sid / "diarization_estimates_mm_libricss.rttm")
        ):
            raise ValueError(f"Changed observation or activity in {sid}")
        if a.stage == "gss":
            return None
        if a.stage == "asr" and not dest.is_file():
            with tempfile.TemporaryDirectory(dir=a.predictions) as tmp:
                stage = Path(tmp) / "scores.json"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "evaluation.rebuild.libricss_gss_asr",
                        str(a.archive),
                        str(work),
                        str(a.manifest),
                        str(a.cache),
                        str(stage),
                        *(["--gpu"] if a.recognition_device == "cuda" else []),
                    ],
                    check=True,
                )
                stage.rename(dest)
        score = json.loads(dest.read_text())
        if score.get("recognition_device", "cpu") != a.recognition_device:
            raise ValueError(f"Unexpected recognition device in {sid}")
        if (
            score["session"] != sid
            or score["gss_receipt_sha256"] != digest(receipt)
            or score["reference_sha256"]
            != digest(capture[sid].parents[1] / "transcription/meeting_info.txt")
        ):
            raise ValueError(f"Changed separation or transcript in {sid}")
        if (
            score["asr_archive_sha256"]
            != "a98f8ff5f60540445bea28336e5a77afb6b3bec47e0e07816e089e2203a3717d"
        ):
            raise ValueError(f"Unexpected ASR archive in {sid}")
        expected_segments = [
            (segment["speaker"], segment["start"])
            for segment in sorted(r["segments"], key=lambda x: x["start"])
        ]
        actual_segments = [(s["speaker"], s["start"]) for s in score["segments"]]
        if expected_segments != actual_segments:
            raise ValueError(f"Missing, changed, or reordered GSS segment in {sid}")
        words, errors, lexical_floor = independent_counts(
            capture[sid].parents[1] / "transcription/meeting_info.txt",
            score["segments"],
        )
        if (words, errors) != (score["words"], score["errors"]):
            raise ValueError(f"Independent cpWER disagrees with MeetEval in {sid}")
        return dict(
            session=sid,
            words=score["words"],
            errors=score["errors"],
            lexical_error_lower_bound=lexical_floor,
            sha256=digest(dest),
            gss_seconds=r["seconds"],
            asr_seconds=score["seconds"],
            segments=len(score["segments"]),
            pause_split_fallbacks=score.get("pause_split_fallbacks", []),
        )

    if a.stage == "score" and {f.stem for f in a.predictions.glob("*.json")} != ids:
        raise ValueError("Incomplete or unexpected LibriCSS ASR recordings")
    with ThreadPoolExecutor(a.workers) as workers:
        rows = list(workers.map(process, [a.session] if a.session else sorted(ids)))
    if a.stage == "score":
        words = sum(r["words"] for r in rows)
        errors = sum(r["errors"] for r in rows)
        lexical_floor = sum(r["lexical_error_lower_bound"] for r in rows)
        groups = {}
        for row in rows:
            key = row["session"].split("_session")[0]
            group = groups.setdefault(key, dict(words=0, errors=0, recordings=0))
            group["words"] += row["words"]
            group["errors"] += row["errors"]
            group["recordings"] += 1
        for group in groups.values():
            group["cpWER"] = group["errors"] / group["words"]
        with a.output.open("x") as f:
            json.dump(
                dict(
                    complete=True,
                    recognition_device=a.recognition_device,
                    **({"activity_framing": a.activity_framing} if a.activity_framing != "center" else {}),
                    **({"beamformer": a.beamformer} if a.beamformer != "segment" else {}),
                    sessions=rows,
                    words=words,
                    errors=errors,
                    cpWER=errors / words,
                    lexical_error_lower_bound=lexical_floor,
                    lexical_wer_lower_bound=lexical_floor / words,
                    lexical_bound_definition="Minimum edits required by the token multiset of each meeting, allowing arbitrary reordering and speaker reassignment. Hypothesis tokens and references are fixed.",
                    by_overlap_condition=groups,
                    unsplit_fallback_segments=sum(
                        len(r["pause_split_fallbacks"]) for r in rows
                    ),
                    independent_check="per-recording RapidFuzz edit distances + SciPy Hungarian match agree with MeetEval",
                    conditioning=f"7 original channels, four-channel estimated RTTM, {a.initialization} GSS initialization",
                    scope="whole-corpus release-path comparison; exact author seven-channel initialization unconfirmed",
                ),
                f,
                indent=1,
            )


if __name__ == "__main__":
    main()
