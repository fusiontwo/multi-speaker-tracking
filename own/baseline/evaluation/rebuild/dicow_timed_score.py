"""Score DiCoW's time-stamped output with the published AMI five-second tcpWER."""

from evaluation.rebuild.benchmark import registered_ids

import argparse
import gzip
import itertools
from importlib.metadata import version
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import meeteval
from meeteval.io import SegLST
from meeteval.wer.wer.cp import cp_word_error_rate

from evaluation.io import digest
from evaluation.rebuild.ami_asr_score import series_interval
from evaluation.rebuild.score import interval_ratio

ROOT = Path(__file__).resolve().parents[2]


def hypothesis(sid, result, normalize, truncate):
    segments = []
    rejected = 0
    for speaker, transcript in result["timed_streams"].items():
        marks = list(re.finditer(r"<\|([\d.]+)\|>", transcript))
        for left, right in itertools.pairwise(marks):
            words = transcript[left.end() : right.start()].strip()
            if not words:
                continue
            start, end = float(left[1]), float(right[1])
            if end > result["audio_seconds"] + 5.0:
                rejected += 1
                continue
            if end < start:
                raise ValueError(f"Backward nonempty segment in {sid}/{speaker}")
            segments.append(
                {
                    "session_id": sid,
                    "speaker": speaker,
                    "start_time": start,
                    "end_time": end,
                    "words": normalize(truncate(words)),
                }
            )
    if not segments:
        segments.append(
            {
                "session_id": sid,
                "speaker": "",
                "start_time": 0.0,
                "end_time": 0.0,
                "words": "",
            }
        )
    return SegLST(segments), rejected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("supervisions", "predictions", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--complete", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(ROOT / "vendor/ts_asr_whisper/src"))
    from data.postprocess import truncate_at_repeating_ngram
    from txt_norm import get_text_norm

    normalize = get_text_norm("whisper_nsf")
    refs = defaultdict(list)
    if a.supervisions.suffix == ".json":
        for segment in SegLST.load(a.supervisions):
            refs[segment["session_id"]].append(
                {**segment, "words": normalize(segment["words"])}
            )
    else:
        with gzip.open(a.supervisions, "rt") as src:
            for line in src:
                r = json.loads(line)
                sid = r["recording_id"]
                refs[sid].append(
                    {
                        "session_id": sid,
                        "speaker": r["speaker"],
                        "start_time": r["start"],
                        "end_time": r["start"] + r["duration"],
                        "words": normalize(r["text"]),
                    }
                )
    selected = sorted(a.predictions.glob("*.json"))
    if (
        set(refs) != registered_ids("ami")
        or not {p.stem for p in selected} <= set(refs)
        or not selected
        or (a.complete and {p.stem for p in selected} != set(refs))
    ):
        raise ValueError("Expected matching AMI SDM test recordings")
    rows = {}
    for path in selected:
        sid = path.stem
        r = json.loads(path.read_text())
        if r["session"] != sid or r["decoder"] != "dicow_v3_beam_joint_diar":
            raise ValueError(path)
        ref = SegLST(refs[sid])
        hyp, rejected = hypothesis(sid, r, normalize, truncate_at_repeating_ngram)
        tcp = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=5)[sid]
        cp = meeteval.wer.cpwer(reference=ref, hypothesis=hyp)[sid]
        if cp.length != tcp.length:
            raise ValueError(f"Reference denominator mismatch in {sid}")
        # Isolate the English word boundaries carried by timestamp tokens.
        # Both variants use the same complete text before any segment filters.
        gold = defaultdict(list)
        for utterance in sorted(refs[sid], key=lambda u: u["start_time"]):
            gold[utterance["speaker"]].append(utterance["words"])
        gold = {s: " ".join(parts) for s, parts in gold.items()}
        boundary_errors = {}
        for name, separator in (("removed", ""), ("separated", " ")):
            streams = {
                s: normalize(re.sub(r"<\|[\d.]+\|>", separator, text))
                for s, text in r["timed_streams"].items()
            }
            control = cp_word_error_rate(
                gold, streams, reference_sort=False, hypothesis_sort=False
            )
            if control.length != tcp.length:
                raise ValueError(
                    f"Reference denominator mismatch in text control for {sid}"
                )
            boundary_errors[name] = control.errors
        rows[sid] = {
            "tcp_errors": tcp.errors,
            "cp_errors": cp.errors,
            "words": tcp.length,
            "tcp_substitutions": tcp.substitutions,
            "tcp_deletions": tcp.deletions,
            "tcp_insertions": tcp.insertions,
            "seconds": r["seconds"],
            "duration": r["audio_seconds"],
            "peak_cuda_bytes": r["cuda_bytes"],
            "peak_rss_kib": r["peak_rss_kib"],
            "out_of_bounds_hypothesis_segments": rejected,
            "prediction_sha256": digest(path),
            "raw_tokenizer_errors": boundary_errors["removed"],
            "word_boundary_errors": boundary_errors["separated"],
            "word_boundary_delta": boundary_errors["separated"]
            - boundary_errors["removed"],
        }
    values = list(rows.values())
    report = {
        "tcpWER": interval_ratio(values, "tcp_errors", "words"),
        "cpWER": interval_ratio(values, "cp_errors", "words"),
        "unfiltered_timestamp_removed_cpWER": interval_ratio(
            values, "raw_tokenizer_errors", "words"
        ),
        "unfiltered_timestamp_separated_cpWER": interval_ratio(
            values, "word_boundary_errors", "words"
        ),
        "unfiltered_timestamp_boundary_delta": interval_ratio(
            values, "word_boundary_delta", "words"
        ),
        "seconds": sum(r["seconds"] for r in values),
        "audio_seconds": sum(r["duration"] for r in values),
        "peak_cuda_bytes": max(
            (r["peak_cuda_bytes"] for r in values if r["peak_cuda_bytes"] is not None),
            default=None,
        ),
        "peak_rss_kib": max(r["peak_rss_kib"] for r in values),
    }
    if len(rows) < 2:
        for value in report.values():
            if isinstance(value, dict) and "ci95" in value:
                value["ci95"] = None
    report["rtf"] = report["seconds"] / report["audio_seconds"]
    report["series_cluster_tcpWER"] = series_interval(rows, "tcp_errors")
    report["series_cluster_boundary_delta"] = series_interval(
        rows, "word_boundary_delta"
    )
    a.out.write_text(
        json.dumps(
            {
                "paper": "SE-DiCoW Table 1, DiCoW v3.3 turbo with DiariZen, 5s tcpWER 18.6%",
                "hypothesis": "Author timed output grammar, 5s overflow allowance, author repeated-ngram filter and whisper_nsf normalization",
                "supervisions_sha256": digest(a.supervisions),
                "meeteval_version": version("meeteval"),
                "complete": set(refs) == set(rows),
                "summary": report,
                "meetings": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
