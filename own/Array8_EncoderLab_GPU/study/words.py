"""Reference alignment, attribution and deterministic display windows."""

import csv
import json
import re
from .blocks import blocks as blocks
from xml.etree import ElementTree
from rapidfuzz.distance import Levenshtein
from .score import pct
from tools.paths import ROOT

BRANCHES = ("spatial", "acoustic", "context")


def transcription(s, c, end):
    # Use file order for overlapping LibriCSS utterances, not fabricated word timestamps.
    p = ROOT.parents[1]
    rows = []
    if c == "libricss":
        cond, num = s.split("_")
        (f,) = (
            p / "practice/datasets/libri_css/exp/data-orig/for_release" / cond
        ).glob("*_" + num + "_actual*/transcription/meeting_info.txt")
        for line in csv.DictReader(f.open(), delimiter="\t"):
            a, b = float(line["start_time"]), float(line["end_time"])
            if a < end:
                rows.extend(
                    (a, b, line["speaker"], w) for w in line["transcription"].split()
                )
        return rows, str(f)
    if c == "ami":
        base = p / "ami-test-data/amicorpus/ami_public_manual_1.6.2/words"
        for id in "ABCD":
            for w in ElementTree.parse(base / f"{s}.{id}.words.xml").iter("w"):
                if not w.get("punc") and w.get("starttime") and w.get("endtime"):
                    a, b = float(w.get("starttime")), float(w.get("endtime"))
                    if a < b and a < end:
                        rows.append((a, b, id, w.text or ""))
        return sorted(rows), str(base / f"{s}.*.words.xml")
    if c == "notsofar":
        (f,) = (
            ROOT.parent
            / "data/notsofar/raw/benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG"
            / s
        ).glob("gt_transcription.json")
        for u in json.loads(f.read_text()):
            for w, a, b in u["word_timing"]:
                if a < b and a < end:
                    rows.append((a, b, u["speaker_id"], w))
        return sorted(rows), str(f)
    return [], ""


def norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def align(rows, words):
    ref = [x for x in rows if norm(x[-1])]
    hyp = [(i, w) for i, w in enumerate(words) if norm(w["word"])]
    ops = Levenshtein.opcodes(
        [norm(x[-1]) for x in ref], [norm(w["word"]) for _, w in hyp]
    )
    aligned = []
    for tag, i, j, k, hyp_end in ops:
        for t in range(max(j - i, hyp_end - k)):
            a, b, id, txt = ref[i + t] if i + t < j else ("", "", "", "")
            num, w = hyp[k + t] if k + t < hyp_end else ("", {})
            aligned.append(
                dict(
                    op=tag,
                    ref_index=i + t if txt else "",
                    ref_start=a,
                    ref_end=b,
                    reference=id,
                    ref_word=txt,
                    asr_index=num,
                    emit_grid_s=w.get("emit_grid_s", ""),
                    word=w.get("word", ""),
                    **{z: w.get(z, "") for z in BRANCHES},
                )
            )
    # Left-normalize deletions of a repeated phrase, retaining edit cost.
    # E.g. IT SOUNDED DULL IT SOUNDED STRANGE -> [delete first three].
    keys = ["asr_index", "emit_grid_s", "word", *BRANCHES, "op"]
    for k in reversed(range(len(aligned))):
        if aligned[k]["op"] != "delete":
            continue
        i = k
        while i and aligned[i - 1]["op"] == "delete":
            i -= 1
        if (
            i
            and aligned[i - 1]["op"] == "equal"
            and norm(aligned[i - 1]["word"]) == norm(aligned[k]["ref_word"])
        ):
            for key in keys:
                aligned[i - 1][key], aligned[k][key] = (
                    aligned[k][key],
                    aligned[i - 1][key],
                )
    return aligned


def attribution(lines, branch, lookup):
    matches = [q for q in lines if q["op"] == "equal"]
    err = sum(lookup.get(q[branch]) != q["reference"] for q in matches)
    n = sum(bool(q["ref_word"]) for q in lines)
    return dict(
        ref_words=n,
        matched=len(matches),
        sub=sum(q["op"] == "replace" for q in lines),
        ins=sum(q["op"] == "insert" for q in lines),
        deleted=sum(q["op"] == "delete" for q in lines),
        asr_wer_pct=pct(len(lines) - len(matches), n),
        wrong_speaker=err,
        attribution_error_pct=pct(err, len(matches)),
        matched_unk=sum(q[branch] == "UNK" for q in matches),
    )


def candidates(lines, lookups):
    for i in range(len(lines) - 3):
        span = lines[i : i + 4]
        if not all(r["op"] == "equal" for r in span):
            continue
        if span[-1]["asr_index"] - span[0]["asr_index"] != 3:
            continue
        a, b, c, d = [q["reference"] for q in span]
        if a != b or c != d or b == c:
            continue
        hits = {
            k: [lookups[k].get(q[k]) == q["reference"] for q in span] for k in BRANCHES
        }
        perfect = [k for k, v in hits.items() if all(v)]
        if len(perfect) == 1:
            category = perfect[0]
        elif not perfect and all(map(any, zip(*hits.values()))):
            category = "complement"
        elif not any(map(any, hits.values())):
            category = "failure"
        else:
            continue
        for_case = [
            dict(q, **{k + "_mapped": lookups[k].get(q[k], "") for k in BRANCHES})
            for q in span
        ]
        yield category, for_case
