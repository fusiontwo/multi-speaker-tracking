"""Session-paired scoring of NOTSOFAR diarization and speaker-attributed ASR."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from meeteval.wer.wer.cp import cp_word_error_rate

from evaluation.intervals import activity_segments, by_speaker, duration, intersect
from evaluation.metrics import diarization
from evaluation.asr import without_markup


def interval_ratio(rows, numerator, denominator):
    values = np.array([[r[numerator], r[denominator]] for r in rows], dtype=float)
    rng = np.random.default_rng(20261123)
    samples = values[rng.integers(len(rows), size=(5000, len(rows)))].sum(axis=1)
    samples = samples[samples[:, 1] > 0]
    total, den = values.sum(axis=0)
    if not den:
        return dict(n=len(rows), estimate=None, ci95=None, denominator=0)
    ci = np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975]).tolist()
    return dict(n=len(rows), estimate=total / den, ci95=ci, denominator=den)


def score_activity(ref, prediction):
    uem = ref["uem"] or [[0, ref["duration"]]]
    result = diarization(ref["reference"], prediction["segments"], uem)
    mapping = result["mapping"]
    rr = by_speaker(ref["reference"], uem)
    hh = by_speaker(prediction["segments"], uem)
    joint = {"r:" + s: v for s, v in rr.items()} | {"h:" + s: v for s, v in hh.items()}
    row = defaultdict(float)
    for start, end, active in activity_segments(joint, uem):
        rs = {s[2:] for s in active if s.startswith("r:")}
        hs = {s[2:] for s in active if s.startswith("h:")}
        matches = sum(mapping.get(h) in rs for h in hs)
        errors = (max(len(rs), len(hs)) - matches) * (end - start)
        for prefix in ("all", str(min(len(rs), 3))):
            row[prefix + "_errors"] += errors
            row[prefix + "_ref"] += len(rs) * (end - start)
            row[prefix + "_miss"] += max(0, len(rs) - len(hs)) * (end - start)
    row.update(
        {
            k: result[k]
            for k in (
                "count_absolute_error",
                "exact_count",
                "miss_seconds",
                "false_alarm_seconds",
                "confusion_seconds",
            )
        }
    )
    row.update(
        seconds=prediction["inference_seconds"],
        duration=prediction["input_seconds"],
        count=1,
        cuda=prediction["peak_cuda_allocated_bytes"],
        rss_kib=prediction["peak_rss_kib"],
    )
    inverse = {r: h for h, r in mapping.items()}
    for speaker, spans in rr.items():
        for i, (a, b) in enumerate(spans):
            if i == 0 and a >= 30:
                event = "insertion"
            elif i > 0 and a - spans[i - 1][1] >= 30:
                event = "reappearance"
            else:
                continue
            window = [[a, min(a + 2, b)]]
            correct = duration(intersect(window, hh.get(inverse.get(speaker), [])))
            row[event + "_events"] += 1
            row[event + "_misses"] += int(correct < 0.5 * duration(window))
    assert abs(row["all_errors"] - result["DER"] * row["all_ref"]) < 1e-6
    return row


def tokens(text):
    # Preserve all Unicode words, including non-English substitutions, with ASCII apostrophes.
    text = (
        unicodedata.normalize("NFKC", without_markup(text)).casefold().replace("’", "'")
    )
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text, re.UNICODE))


def reference_text(session, start=60.0, end=90.0):
    streams = defaultdict(list)
    words = sorted(
        (a, b, u["speaker"], w)
        for u in session["utterances"]
        for w, a, b in u.get("word_timing", [])
        if start <= (a + b) / 2 < end
    )
    for _, __, spk, w in words:
        streams[spk].append(w)
    return {s: tokens(" ".join(ws)) for s, ws in streams.items()}


def score_words(ref, pred, lexical_only=False):
    if "streams" in pred:
        streams = {s: tokens(t) for s, t in pred["streams"].items()}
    elif lexical_only:
        # Preserve the emitted speaker assignments when malformed timestamps
        # prevent the official parser from returning a segment.
        fields = re.split(r"\[(S\d+)\]", pred["text"])
        grouped = defaultdict(list)
        for speaker, text in zip(fields[1::2], fields[2::2]):
            grouped[speaker].append(re.sub(r"\[-?\d+(?:\.\d+)?\]", " ", text))
        streams = {s: tokens(" ".join(ws)) for s, ws in grouped.items()}
    else:
        grouped = defaultdict(list)
        for seg in sorted(pred["segments"], key=lambda x: x["start"]):
            grouped[str(seg["speaker"])].append(seg["text"])
        streams = {s: tokens(" ".join(ws)) for s, ws in grouped.items()}
    stats = cp_word_error_rate(
        ref, streams, reference_sort=False, hypothesis_sort=False
    )
    return dict(
        errors=stats.errors,
        words=stats.length,
        seconds=pred["seconds"],
        duration=30,
        capped=int(pred.get("generated_tokens", -1) == pred.get("token_cap", 0)),
        one=1,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cohort", "results", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--previous-dicow",
        type=Path,
        help="Check literal tokenizer transcripts against an earlier DiCoW mask run",
    )
    args = p.parse_args()
    with args.manifest.open() as manifest:
        sessions = [json.loads(line) for line in manifest]
    gold = {
        s["session"]: s
        for s in sessions
        if s["dataset"] == "notsofar" and s["split"] == "dev"
    }
    all_results = {}
    for model in ("community1", "diarizen", "nemotron_offline", "nemotron_low_latency"):
        rows = {}
        for sid in sorted(gold):
            path = args.results / model / (sid + ".json")
            if path.exists():
                ref = json.loads((args.cohort / path.name).read_text())
                rows[sid] = score_activity(ref, json.loads(path.read_text()))
        if not rows:
            continue
        pairs = (
            [(n + "_errors", n + "_ref") for n in ("all", "1", "2", "3")]
            + [(n + "_misses", n + "_events") for n in ("insertion", "reappearance")]
            + [("seconds", "duration"), ("exact_count", "count")]
        )
        summary = {k: interval_ratio(list(rows.values()), k, v) for k, v in pairs}
        all_results[model] = dict(sessions=rows, summary=summary)
    for experiment in (
        "context",
        "context_lexical",
        "history_text",
        "history_text_lexical",
        "dicow_conditions",
    ):
        groups = defaultdict(dict)
        tokenizer_controls = defaultdict(dict)
        folder = experiment.removesuffix("_lexical")
        files = sorted((args.results / folder).glob("*.json"))
        if folder == "dicow_conditions" and args.previous_dicow:
            previous_files = {p.stem for p in args.previous_dicow.glob("*.json")}
            if not files or {p.stem for p in files} != previous_files:
                raise ValueError("Different DiCoW meeting sets in the two runs")
        for path in files:
            if path.stem not in gold:
                continue
            ref = reference_text(gold[path.stem])
            d = json.loads(path.read_text())
            previous = None
            if folder == "dicow_conditions" and args.previous_dicow:
                previous = json.loads((args.previous_dicow / path.name).read_text())
                for field in ("input_start", "input_end", "upstream"):
                    if previous[field] != d[field]:
                        raise ValueError(f"Different {field} for {path.stem}")
                if set(previous["conditions"]) != set(d["conditions"]):
                    raise ValueError(f"Different mask conditions for {path.stem}")
            for arm, pred in d["conditions"].items():
                groups[arm][path.stem] = score_words(
                    ref, pred, lexical_only=experiment.endswith("_lexical")
                )
                if previous is not None:
                    raw = pred["tokenizer_streams"]
                    old = previous["conditions"][arm]["streams"]
                    errors = score_words(ref, {**pred, "streams": raw})["errors"]
                    canonical = groups[arm][path.stem]
                    tokenizer_controls[arm][path.stem] = {
                        "same_prior_raw_transcript": raw == old,
                        "speakers": len(raw),
                        "raw_errors": errors,
                        "separated_minus_raw_errors": canonical["errors"] - errors,
                        "words": canonical["words"],
                    }
        if not groups:
            continue
        summary = {
            k: interval_ratio(list(group.values()), "errors", "words")
            for k, group in groups.items()
        }
        contrasts = (
            {
                "spatial": ["array_none", "mono_none"],
                "history_mono": ["mono_correct", "mono_none"],
                "history_array": ["array_correct", "array_none"],
                "source_specific": ["array_correct", "array_unrelated"],
                "joint": ["array_correct", "mono_none"],
            }
            if folder == "context"
            else {
                "estimated_cost": ["estimated", "oracle"],
                "delay_cost": ["delayed_1s", "estimated"],
            }
        )
        if folder == "context":
            contrasts["interaction"] = [
                "array_correct",
                "array_none",
                "mono_correct",
                "mono_none",
            ]
        elif folder == "history_text":
            contrasts = {
                "plain_history": ["same", "empty"],
                "source_specific": ["same", "unrelated"],
            }
        for name, arms in contrasts.items():
            paired = []
            for sid, x in groups[arms[0]].items():
                er = [groups[k][sid]["errors"] for k in arms]
                diff = er[0] - er[1] if len(er) == 2 else er[0] - er[1] - er[2] + er[3]
                paired.append(dict(diff=diff, words=x["words"]))
            summary[name] = interval_ratio(paired, "diff", "words") | {
                "improved": sum(r["diff"] < 0 for r in paired),
                "worse": sum(r["diff"] > 0 for r in paired),
            }
        all_results[experiment] = dict(arms=groups, summary=summary)
        if tokenizer_controls:
            all_results[experiment]["tokenizer_control"] = {
                arm: {
                    "meetings": rows,
                    "raw_cpWER": interval_ratio(
                        list(rows.values()), "raw_errors", "words"
                    ),
                    "boundary_delta": interval_ratio(
                        list(rows.values()), "separated_minus_raw_errors", "words"
                    ),
                }
                for arm, rows in tokenizer_controls.items()
            }
    args.output.write_text(json.dumps(all_results, indent=1))


if __name__ == "__main__":
    main()
