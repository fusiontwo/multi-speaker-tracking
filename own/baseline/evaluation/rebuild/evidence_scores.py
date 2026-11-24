"""Aggregate held-out word error and predictive log loss with paired resampling."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from evaluation.rebuild.score import interval_ratio, reference_text, score_words


def paired(rows, num, den, unit):
    groups = defaultdict(lambda: {"score": 0.0, "den": 0.0})
    for row in rows:
        groups[row[unit]]["score"] += num(row)
        groups[row[unit]]["den"] += den(row)
    return interval_ratio(list(groups.values()), "score", "den")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "runs", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--scores",
        type=Path,
        help="Hold decodes fixed and read independently recomputed lexical target scores",
    )
    a = p.parse_args()
    refs = {
        s["session"]: s
        for s in map(json.loads, a.manifest.open())
        if s["dataset"] == "notsofar" and s["split"] == "test"
    }
    rows = []
    for path in sorted(a.runs.glob("MTG*.json")):
        row = json.loads(path.read_text())
        scores = json.loads((a.scores / path.name).read_text()) if a.scores else row
        if scores.get("reference_format") != "lexical_without_annotations_v2":
            raise ValueError(
                "Expected released annotation markers to be excluded from lexical targets"
            )
        for key in ("session", "unrelated", "history_tokens", "waveform_sha256"):
            if scores[key] != row[key]:
                raise ValueError("Mismatched fixed inputs in " + path.name)
        row.update(
            bits=scores["bits"],
            counts=scores["counts"],
            reference_sha256=scores["reference_sha256"],
        )
        s = refs[path.stem]
        meta = s["metadata"]
        row.update(
            room=meta["Room"],
            topic=meta["Topic"],
            other_topic=refs[row["unrelated"]]["metadata"]["Topic"],
        )
        gold = reference_text(s)
        row["asr"] = {
            k: score_words(gold, v | {"seconds": None})
            for k, v in row["decodes"].items()
        }
        rows.append(row)
    if len(rows) != 80:
        raise ValueError("The organizer test roster has 80 meetings")
    conditions = list(rows[0]["bits"])
    total = {role: {} for role in rows[0]["counts"]}
    for role, arms in total.items():
        for k in conditions:
            arms[k] = paired(
                rows,
                lambda r: r["bits"][k][role],
                lambda r: r["counts"][role],
                "session",
            )
    contrasts = {}
    comparisons = {
        "array_given_empty": ("mono_empty_0", "array_empty_0"),
        "context_given_mono": ("mono_empty_0", "mono_same_32"),
        "context_given_array": ("array_empty_0", "array_same_32"),
        "unrelated_given_array": ("array_empty_0", "array_unrelated_32"),
        "array_given_context": ("mono_same_32", "array_same_32"),
        "source_given_mono": ("mono_unrelated_32", "mono_same_32"),
        "source_given_array": ("array_unrelated_32", "array_same_32"),
        "eight_given_array": ("array_empty_0", "array_same_8"),
        "longer_given_array": ("array_same_8", "array_same_32"),
    }
    for role in total:
        per = {}
        for name, (before, after) in comparisons.items():
            num = lambda r: r["bits"][before][role] - r["bits"][after][role]
            den = lambda r: r["counts"][role]
            per[name] = {u: paired(rows, num, den, u) for u in ("session", "room")}

        def interaction(r):
            v = r["bits"]
            return (v["array_empty_0"][role] - v["array_same_32"][role]) - (
                v["mono_empty_0"][role] - v["mono_same_32"][role]
            )

        per["interaction"] = {
            u: paired(rows, interaction, lambda r: r["counts"][role], u)
            for u in ("session", "room")
        }
        contrasts[role] = per
    asr = {}
    if all(len(r["asr"]) == 6 for r in rows):
        sample = rows[0]["asr"]
        for k in sample:
            asr[k] = paired(
                rows,
                lambda r: r["asr"][k]["errors"],
                lambda r: r["asr"][k]["words"],
                "session",
            )
        diffs = {}
        for name, (before, after) in comparisons.items():
            if before not in sample or after not in sample:
                continue
            diffs[name] = {
                u: paired(
                    rows,
                    lambda r: r["asr"][before]["errors"] - r["asr"][after]["errors"],
                    lambda r: r["asr"][before]["words"],
                    u,
                )
                for u in ("session", "room")
            }

        def error_interaction(row):
            v = row["asr"]
            return (v["array_empty_0"]["errors"] - v["array_same_32"]["errors"]) - (
                v["mono_empty_0"]["errors"] - v["mono_same_32"]["errors"]
            )

        diffs["interaction"] = {
            u: paired(
                rows, error_interaction, lambda r: r["asr"]["mono_empty_0"]["words"], u
            )
            for u in ("session", "room")
        }
        asr["paired_reduction"] = diffs
    report = dict(
        meetings=len(rows),
        rooms=dict(Counter(r["room"] for r in rows)),
        history_token_range=[
            min(r["history_tokens"] for r in rows),
            median(r["history_tokens"] for r in rows),
            max(r["history_tokens"] for r in rows),
        ],
        same_topic_other_history=sum(r["topic"] == r["other_topic"] for r in rows),
        means_bits_per_token=total,
        gains_bits_per_token=contrasts,
        cpwer=asr,
    )
    a.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
