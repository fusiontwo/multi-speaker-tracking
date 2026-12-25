"""Read out unmodified Nemotron slots with the same word-voting rule and no registry."""

import csv
import json
import numpy as np
from decoder.speaker import Transcript
from tools.analyze_phase import RUN, read
from tools.csv_log import TurnLogs


def timed_words(words, scores):
    # The 10 ms grid position fully determines the original 400 ms causal vote.
    result = []
    for w in words:
        frame = round(float(w["emit_grid_s"]) * 100)
        end = max(1, frame - 40)
        part = scores[max(0, end - 24) : end]
        v = (part * (part >= 0.5)).sum(0)
        result.append("S" + str(v.argmax() + 1) if v.max() > 0 else "UNK")
    return result


def export(meta):
    d = meta.parent
    s = d.name
    manifest = json.loads(meta.read_text())
    if manifest["start_s"] != 0:
        raise ValueError("This experiment expects full recordings starting at 0")
    native = np.load(RUN / "controls" / f"{s}.npz")
    h = np.load(d / "activity.npz")
    words = read(d / "words.csv")
    # Activity in the two prototype branches is binary. Cross-check original votes.
    for k in ("spatial", "acoustic"):
        assert timed_words(words, h[k]) == [w[k] for w in words]
    scores = native["scores"].reshape(-1, 8)
    ids = timed_words(words, scores)
    extra = d / "native"
    extra.mkdir(exist_ok=True)
    table = [dict(w, native_context=i) for w, i in zip(words, ids, strict=True)]
    if (extra / "words.csv").exists() and (extra / "context_log.csv").exists():
        if read(extra / "words.csv") == table:
            print(s, "word attributions unchanged")
            return
    logs = TurnLogs(["context"], extra)
    with (extra / "words.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*words[0], "native_context"])
        writer.writeheader()
        writer.writerows(table)
    tr = Transcript()
    tr.words = [[float(w["emit_grid_s"]), i, w["word"]] for w, i in zip(words, ids)]
    logs.close({"context": tr})
    print(s, len(words), len(set(ids) - {"UNK"}), ids.count("UNK"))


if __name__ == "__main__":
    for meta in sorted(RUN.glob("*/run.json")):
        if (RUN / "controls" / f"{meta.parent.name}.npz").exists():
            export(meta)
