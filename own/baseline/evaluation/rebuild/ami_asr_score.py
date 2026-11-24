"""Score full-meeting AMI speaker streams with the authors' English normalization."""

import argparse
import json
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from meeteval.wer.wer.cp import cp_word_error_rate
from evaluation.rebuild.score import interval_ratio


def series_interval(rows, numerator):
    """Keep AMI recordings a–d from the same series together in resampling."""
    grouped = defaultdict(lambda: {"errors": 0, "words": 0})
    for sid, row in rows.items():
        if sid[-1] not in "abcd":
            raise ValueError(f"Unrecognized AMI test session: {sid}")
        group = grouped[sid[:-1]]
        group["errors"] += row[numerator]
        group["words"] += row["words"]
    estimate = interval_ratio(list(grouped.values()), "errors", "words")
    if len(grouped) == 1:
        estimate["ci95"] = None
    return estimate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("receipt", "words", "predictions", "output"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--supervisions",
        type=Path,
        help="Author full-corpus-asr AMI SDM test supervisions from mt-asr-data-prep",
    )
    p.add_argument(
        "--previous",
        type=Path,
        help="Compare token-only transcripts with a previous independent run",
    )
    a = p.parse_args()
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "vendor/ts_asr_whisper/src")
    )
    from txt_norm import get_text_norm

    normalize = get_text_norm("whisper_nsf")
    refs = defaultdict(lambda: defaultdict(list))
    if a.supervisions:
        with gzip.open(a.supervisions, "rt") as f:
            for line in f:
                v = json.loads(line)
                refs[v["recording_id"]][v["speaker"]].append(
                    (v["start"], normalize(v["text"]))
                )
        if len(refs) != 16:
            raise ValueError("Incomplete author supervision cohort")
    rows = {}
    for rec in json.loads(a.receipt.read_text()):
        sid = rec["session"]
        hyp = json.loads((a.predictions / (sid + ".json")).read_text())
        gold = {}
        for file in sorted(a.words.glob(sid + ".*.words.xml")):
            words = [
                w.text
                for w in ET.parse(file).getroot().findall("w")
                if w.text and w.get("punc") != "true"
            ]
            gold[file.name.split(".")[1]] = normalize(" ".join(words))
        if not gold:
            raise ValueError("Missing word-level transcription for " + sid)
        est = {s: normalize(t) for s, t in hyp["streams"].items()}
        manual = cp_word_error_rate(
            gold, est, reference_sort=False, hypothesis_sort=False
        )
        if a.supervisions:
            gold = {
                k: " ".join(text for _, text in sorted(parts))
                for k, parts in refs[sid].items()
            }
        cp = cp_word_error_rate(gold, est, reference_sort=False, hypothesis_sort=False)
        rows[sid] = dict(
            errors=cp.errors,
            unassigned_output_words=sum(
                len(est[hyp_id].split())
                for ref_id, hyp_id in cp.assignment
                if ref_id is None and hyp_id is not None
            ),
            xml_word_errors=manual.errors,
            xml_word_count=manual.length,
            words=cp.length,
            insertions=cp.insertions,
            deletions=cp.deletions,
            substitutions=cp.substitutions,
            cpwer=cp.error_rate,
            seconds=hyp["seconds"],
            duration=hyp["audio_seconds"],
            speakers=len(gold),
            predicted=len(est),
            cuda_bytes=hyp["cuda_bytes"],
            peak_rss_kib=hyp["peak_rss_kib"],
        )
        if "tokenizer_streams" in hyp:
            raw = {s: normalize(t) for s, t in hyp["tokenizer_streams"].items()}
            raw_cp = cp_word_error_rate(
                gold, raw, reference_sort=False, hypothesis_sort=False
            )
            rows[sid]["raw_tokenizer_errors"] = raw_cp.errors
            rows[sid]["boundary_error_delta"] = cp.errors - raw_cp.errors
        if a.previous:
            old = json.loads((a.previous / (sid + ".json")).read_text())
            if (old["mask_sha256"], old["source_sha256"]) != (
                hyp["mask_sha256"],
                hyp["source_sha256"],
            ):
                raise ValueError(f"Different inputs in previous run: {sid}")
            rows[sid]["same_original_tokenizer_transcripts"] = (
                old["streams"] == hyp["tokenizer_streams"]
            )
    if len(rows) != 16:
        raise ValueError("Expected the full AMI test cohort")
    data = list(rows.values())
    summary = interval_ratio(data, "errors", "words")
    summary["series_cluster_cpWER"] = series_interval(rows, "errors")
    if any("raw_tokenizer_errors" in row for row in data):
        summary["raw_tokenizer_cpWER"] = interval_ratio(
            data, "raw_tokenizer_errors", "words"
        )
        summary["segment_boundary_delta"] = interval_ratio(
            data, "boundary_error_delta", "words"
        )
        summary["series_cluster_boundary_delta"] = series_interval(
            rows, "boundary_error_delta"
        )
    if a.previous:
        summary["recordings_matching_prior_raw_transcript"] = sum(
            row["same_original_tokenizer_transcripts"] for row in data
        )
    summary.update(
        excess_output_stream_meetings=sum(x["predicted"] > x["speakers"] for x in data),
        unassigned_output_words=sum(x["unassigned_output_words"] for x in data),
        insertions=sum(x["insertions"] for x in data),
        deletions=sum(x["deletions"] for x in data),
        substitutions=sum(x["substitutions"] for x in data),
        seconds=sum(x["seconds"] for x in data),
        rtf=sum(x["seconds"] for x in data) / sum(x["duration"] for x in data),
        peak_cuda=max(x["cuda_bytes"] for x in data),
        peak_rss_kib=max(x["peak_rss_kib"] for x in data),
        alternative_full_xml=interval_ratio(data, "xml_word_errors", "xml_word_count"),
        reference="author full-corpus-asr Lhotse supervisions, normalized per utterance"
        if a.supervisions
        else "whole AMI manual-1.6.2 word tiers",
        supervisions_sha256=hashlib.sha256(a.supervisions.read_bytes()).hexdigest()
        if a.supervisions
        else None,
    )
    a.output.write_text(json.dumps(dict(summary=summary, meetings=rows), indent=1))


if __name__ == "__main__":
    main()
