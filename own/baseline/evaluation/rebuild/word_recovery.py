"""Track correctly attributed reference words across paired free MOSS decodes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from meeteval.wer.wer.cp import cp_word_error_rate
from rapidfuzz.distance import Levenshtein
from evaluation.intervals import by_speaker
from evaluation.rebuild.score import interval_ratio, reference_text, tokens

ARMS = (
    "mono_empty_0",
    "array_empty_0",
    "mono_same_32",
    "mono_unrelated_32",
    "array_same_32",
    "array_unrelated_32",
)


def align(gold, hypothesis):
    cp = cp_word_error_rate(
        gold, hypothesis, reference_sort=False, hypothesis_sort=False
    )
    hits = set()
    wrong = inserted = 0
    for ref, hyp in cp.assignment:
        seq = gold.get(ref, "").split()
        pred = hypothesis.get(hyp, "").split()
        errors = Levenshtein.editops(seq, pred)
        missed = {e.src_pos for e in errors if e.tag != "insert"}
        inserted += sum(e.tag == "insert" for e in errors)
        wrong += len(missed)
        hits.update((ref, i) for i in range(len(seq)) if i not in missed)
    if wrong + inserted != cp.errors:
        raise ValueError("Word attribution and cpWER accounting disagree")
    return hits, inserted


def meeting(row, session):
    words = sorted(
        (a, b, u["speaker"], w)
        for u in session["utterances"]
        for w, a, b in u.get("word_timing", [])
        if 60 <= (a + b) / 2 < 90
    )
    gold = reference_text(session)
    track = by_speaker(session["utterances"], session["uem"])
    index = Counter()
    labels = {}
    for a, b, s, w in words:
        middle = (a + b) / 2
        active = sum(
            any(lo <= middle < hi for lo, hi in turns) for turns in track.values()
        )
        for unit in tokens(w).split():
            key = (s, index[s])
            labels[key] = "overlap" if active >= 2 else "solo"
            index[s] += 1
    if any(index[s] != len(text.split()) for s, text in gold.items()):
        raise ValueError("Tokenization mismatch")
    hit = {}
    insertions = {}
    for arm in ARMS:
        streams = defaultdict(list)
        for seg in sorted(row["decodes"][arm]["segments"], key=lambda r: r["start"]):
            streams[str(seg["speaker"])].append(seg["text"])
        hyp = {s: tokens(" ".join(t)) for s, t in streams.items()}
        hit[arm], insertions[arm] = align(gold, hyp)
    data = {}
    for group in ("all", "solo", "overlap"):
        patterns = Counter()
        for key, label in labels.items():
            if group != "all" and label != group:
                continue
            patterns["".join("1" if key in hit[arm] else "0" for arm in ARMS)] += 1
        data[group] = dict(
            patterns=patterns,
            words=sum(patterns.values()),
            same_only=patterns["000010"],
            same_and_unrelated=patterns["000011"],
            unrelated_only=patterns["000001"],
            lost_from_all_three=sum(
                v
                for pattern, v in patterns.items()
                if pattern.startswith("111") and pattern[4] == "0"
            ),
        )
    return dict(groups=data, insertions=insertions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "runs", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    sessions = {
        r["session"]: r
        for r in map(json.loads, a.manifest.open())
        if r["dataset"] == "notsofar" and r["split"] == "test"
    }
    results = {
        f.stem: meeting(json.loads(f.read_text()), sessions[f.stem])
        for f in sorted(a.runs.glob("MTG*.json"))
    }
    if len(results) != 80:
        raise ValueError("Expected eighty test meetings")
    summary = {}
    for group in ("all", "solo", "overlap"):
        rows = [r["groups"][group] for r in results.values()]
        total = {
            k: sum(r[k] for r in rows)
            for k in (
                "words",
                "same_only",
                "same_and_unrelated",
                "unrelated_only",
                "lost_from_all_three",
            )
        }
        pairs = [
            dict(diff=r["same_only"] - r["unrelated_only"], words=r["words"])
            for r in rows
        ]
        total["same_vs_other_given_four_comparators_miss_per_ref_word"] = (
            interval_ratio(pairs, "diff", "words")
        )
        summary[group] = total
    a.output.write_text(
        json.dumps(dict(arms=ARMS, meetings=results, summary=summary), indent=1)
    )


if __name__ == "__main__":
    main()
