"""Reference alignment, attribution and deterministic display windows."""

import csv
import json
import re
from .blocks import blocks as blocks
from xml.etree import ElementTree
from rapidfuzz.distance import Levenshtein
import numpy as np
from .score import pct
from tools.paths import ROOT

BRANCHES = ("spatial", "acoustic", "context", "native_context")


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


def select(s, words, lines, r, names, meta):
    if s not in ("OV20_session0", "01_00015_dis"):
        return []
    out = []

    def add(tag, why, items):
        for row in items:
            out.append(dict(case=tag, selection=why, session=s, **row))

    if s == "01_00015_dis":
        assert 1023 in meta["context_reset_after_chunks"]
        picked = []
        for i, w in enumerate(words):
            t = float(w["emit_grid_s"])
            if 244.49 <= t <= 251.13:
                frame = round(t * 100) - 40
                ids = np.flatnonzero(r[frame])
                assert len(ids) == 1
                name = names[ids[0]]
                a, b = next(
                    (float(q[3]), float(q[3]) + float(q[4]))
                    for q in (
                        z.split()
                        for z in (ROOT / "data/mtsd" / f"{s}.rttm")
                        .read_text()
                        .splitlines()
                    )
                    if q[7] == name
                    and float(q[3]) <= frame / 100 < float(q[3]) + float(q[4])
                )
                picked.append(
                    dict(
                        **w,
                        asr_index=i,
                        op="estimated",
                        reference=name,
                        ref_start=a,
                        ref_end=b,
                        reset_s=245.52,
                        estimated_time=frame / 100,
                    )
                )
        add(
            "b", "Original window, single RTTM speaker at emission minus 400 ms", picked
        )
        return out
    start = next(i for i, q in enumerate(lines) if q["asr_index"] == 6)
    end = next(i for i, q in enumerate(lines) if q["asr_index"] == 16)
    add(
        "a",
        "Original ASR indices 6-16 and intervening deletions, meeting_info",
        lines[start : end + 1],
    )
    seen = set()
    for i in range(end + 4, len(lines) - 2):
        q = lines[i - 3 : i + 3]
        if (
            any(x["op"] != "equal" for x in q)
            or len(" ".join(x["word"] for x in q)) > 57
        ):
            continue
        seq = [x["reference"] for x in q]
        if seq[2] == seq[3] or len(set(seq[:3])) > 1 or len(set(seq[3:])) > 1:
            continue
        correct = [
            q[2][k] != q[3][k] and "UNK" not in (q[2][k], q[3][k]) for k in BRANCHES
        ]
        case = "c" if correct[0] and not correct[2] else "d" if not any(correct) else ""
        if case and case not in seen:
            add(
                case,
                "First six exact tokens spanning one turn, "
                + (
                    "Spatial detects and tracker fails"
                    if case == "c"
                    else "no system detects with two known IDs"
                ),
                q,
            )
            seen.add(case)
    return out
