"""Score joint transcription on complete-utterance AISHELL-4 excerpts."""

from evaluation.rebuild.benchmark import registered_ids

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def lexical(text):
    # Appendix A.2 strips annotations. The author parser exposes speaker IDs
    # separately; here only the transcript payload contributes characters.
    text = re.sub(r"\s*\(.*?\)", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\[(?!S\d+\]).*?\]", "", text)
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text.casefold() if unicodedata.category(c)[0] in "LN")


def characters(rows):
    streams = defaultdict(list)
    for r in sorted(rows, key=lambda s: s["start"]):
        streams[str(r["speaker"])].extend(lexical(r["text"]))
    return {s: " ".join(chars) for s, chars in streams.items()}


def chronological(rows):
    return "".join(lexical(r["text"]) for r in sorted(rows, key=lambda r: r["start"]))


def padded_strings(streams, size):
    return [s.replace(" ", "") for s in streams.values()] + [""] * (size - len(streams))


def venue(sid):
    return re.fullmatch(r"([LMS]_R\d+)S\d+C\d+", sid)[1]


def venue_totals(rows, keys):
    totals = defaultdict(lambda: defaultdict(float))
    for sid, row in rows.items():
        for key in keys:
            totals[venue(sid)][key] += row[key]
    return dict(totals)


def reference_markup(gold):
    speakers = {}
    parts = []
    for s in sorted(gold, key=lambda r: r["start"]):
        ident = speakers.setdefault(s["speaker"], len(speakers) + 1)
        parts.append(f"[{s['start']:.6f}][S{ident:02d}]{s['text']}[{s['end']:.6f}]")
    return "".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/moss_transcribe_diarize"
    )
    p.add_argument(
        "--score-predictions",
        type=Path,
        help="Score saved full-session MOSS JSON against matching cohort TextGrid files.",
    )
    p.add_argument(
        "--complete",
        action="store_true",
        help="Require every official test TextGrid and report corpus totals",
    )
    p.add_argument(
        "--serving-scorer",
        type=Path,
        help="Optional pinned SGLang-Omni checkout for scoring raw generated text against public TextGrid labels",
    )
    a = p.parse_args()
    if a.score_predictions:
        from meeteval.wer.wer.cp import cp_word_error_rate
        from rapidfuzz.distance import Levenshtein
        from scipy.optimize import linear_sum_assignment

        from evaluation.rebuild.additional_data import read_textgrid

        if a.serving_scorer:
            from evaluation.io import digest

            metric_file = (
                a.serving_scorer / "benchmarks/metrics/transcribe_diarize_metrics.py"
            )
            if (
                digest(metric_file)
                != "b7c08ddd82566d6fc754b99bb9a5024a314a9ade1eadbe14e26e56b340a1bc19"
                or digest(metric_file.with_name("_format.py"))
                != "7350aed2dd3f1a4dc04e80ff51bde568834549e35c172b0b955af987d12604bf"
            ):
                raise ValueError("Unexpected SGLang-Omni metric revision")
            sys.path.insert(0, str(a.serving_scorer.resolve()))
            from benchmarks.metrics.transcribe_diarize_metrics import (
                clean_no_speaker,
                cp_cer_stats,
            )

        scores = {}
        paths = sorted(a.score_predictions.glob("*.json"))
        if a.complete:
            expected = {p.stem for p in a.cohort.glob("*.TextGrid")}
            if expected != registered_ids("aishell4") or {p.stem for p in paths} != expected:
                raise ValueError(
                    "Expected matching predictions for all 20 official test sessions"
                )
        batches = {}
        for path in paths:
            result = json.loads(path.read_text())
            gold = read_textgrid(a.cohort / (path.stem + ".TextGrid"))
            ref_streams = characters(gold)
            hyp_streams = characters(result["segments"])
            cp = cp_word_error_rate(
                ref_streams,
                hyp_streams,
                reference_sort=False,
                hypothesis_sort=False,
            )
            reference = chronological(gold)
            if len(reference) != cp.length:
                raise ValueError("Character denominator disagreement")
            # Independent assignment with explicit empty streams keeps all
            # deletions/insertions when the predicted speaker count differs.
            size = max(len(ref_streams), len(hyp_streams))

            ref_strings = padded_strings(ref_streams, size)
            hyp_strings = padded_strings(hyp_streams, size)
            costs = [
                [Levenshtein.distance(r, h) for h in hyp_strings] for r in ref_strings
            ]
            i, j = linear_sum_assignment(costs)
            if sum(costs[x][y] for x, y in zip(i, j)) != cp.errors:
                raise ValueError(f"Independent cpCER disagreement for {path.stem}")
            cer_errors = Levenshtein.distance(
                reference, chronological(result["segments"])
            )
            scores[path.stem] = {
                "chrono_cer_errors": cer_errors,
                "CER": cer_errors / cp.length,
                "ref_speakers": len(ref_streams),
                "hyp_speakers": len(hyp_streams),
                "errors": cp.errors,
                "insertions": cp.insertions,
                "deletions": cp.deletions,
                "substitutions": cp.substitutions,
                "input_seconds": result["input_seconds"],
                "token_cap": result["token_cap"],
                "reached_eos": result.get("reached_eos"),
                "peak_rss_kib": result.get("peak_rss_kib"),
                "characters": cp.length,
                "cpCER": cp.error_rate,
                "last_reference_end": max(r["end"] for r in gold),
                "last_hypothesis_end": max(
                    (r["end"] for r in result["segments"]), default=None
                ),
                "generated_tokens": result["generated_tokens"],
                "seconds": result["seconds"],
                "cuda_bytes": result["cuda_bytes"],
            }
            if a.serving_scorer:
                marked = reference_markup(gold)
                external = cp_cer_stats(marked, result["text"])
                plain = clean_no_speaker(marked)
                if not external.valid or len(plain) != external.ref_chars:
                    raise ValueError(
                        f"Invalid external reference score for {path.stem}"
                    )
                scores[path.stem].update(
                    serving_cp_errors=external.errors,
                    serving_chars=external.ref_chars,
                    serving_CER_errors=Levenshtein.distance(
                        plain, clean_no_speaker(result["text"])
                    ),
                )
            batches[tuple(result.get("batch", [path.stem]))] = result["seconds"]
        if not scores:
            p.error("No session predictions")
        if a.complete:
            from evaluation.rebuild.score import interval_ratio

            rows = list(scores.values())
            summary = interval_ratio(rows, "errors", "characters")
            duration = sum(r["input_seconds"] for r in rows)
            summary.update(
                normalization="Paper Appendix A.2 annotation stripping, NFKC, case folding, Unicode letters and numbers; speaker IDs from the parser. CER uses segment onset order.",
                independent_cpCER="Exact speaker assignment of RapidFuzz character distances, checked against MeetEval for every meeting",
                macro_meeting_cpCER=sum(r["cpCER"] for r in rows) / len(rows),
                macro_meeting_CER=sum(r["CER"] for r in rows) / len(rows),
                chronological_CER=interval_ratio(
                    rows, "chrono_cer_errors", "characters"
                ),
                cpCER_minus_CER=summary["estimate"]
                - sum(r["chrono_cer_errors"] for r in rows)
                / sum(r["characters"] for r in rows),
                input_seconds=duration,
                decode_seconds=sum(batches.values()),
                rtf=sum(batches.values()) / duration,
                peak_cuda_bytes=max(r["cuda_bytes"] for r in rows),
                peak_rss_kib=max(
                    (r["peak_rss_kib"] for r in rows if r["peak_rss_kib"]), default=None
                ),
                capped=sum(r["generated_tokens"] >= r["token_cap"] for r in rows),
                eos_confirmed=sum(r["reached_eos"] is True for r in rows),
                insertions=sum(r["insertions"] for r in rows),
                deletions=sum(r["deletions"] for r in rows),
                substitutions=sum(r["substitutions"] for r in rows),
            )
            grouped = venue_totals(
                scores, ("characters", "errors", "chrono_cer_errors")
            )
            summary["venues"] = grouped
            summary["cpCER_venue_bootstrap"] = interval_ratio(
                list(grouped.values()), "errors", "characters"
            )
            if a.serving_scorer:
                summary["sglang_scorer_on_public_TextGrid"] = {
                    "revision": "c15bfc80bf873fb339dfc576658d060412653cb5",
                    "cpCER": interval_ratio(rows, "serving_cp_errors", "serving_chars"),
                    "CER": interval_ratio(rows, "serving_CER_errors", "serving_chars"),
                }
            scores = {"summary": summary, "meetings": scores}
        a.out.write_text(json.dumps(scores, indent=2))
        return
    from baselines.moss_transcribe_diarize.run import Transcriber

    a.out.mkdir(parents=True, exist_ok=False)
    model = Transcriber(a.weights)
    for wav in sorted(a.cohort.glob("*.wav")):
        result = model.transcribe(wav, limit=2048)
        gold = json.loads(wav.with_suffix(".json").read_text())
        ref = characters(gold["reference"])
        hyp = characters(result["segments"])
        (a.out / (wav.stem + ".json")).write_text(
            json.dumps(
                {
                    "result": result,
                    "ref_chars": ref,
                    "hyp_chars": hyp,
                    "crop": gold["crop"],
                },
                ensure_ascii=False,
            )
        )
        print(wav.stem, flush=True)


if __name__ == "__main__":
    main()
