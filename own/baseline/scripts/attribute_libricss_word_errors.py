"""Measure the weak-band speaker's word errors in the frozen 60-meeting cpWER output."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from evaluation.io import digest, read_jsonl
from evaluation.rebuild.benchmark import registered_ids


def attribution(ref, hyp, speaker):
    names = sorted(ref)
    refs = [ref[k] for k in names]
    hyps = [hyp[k] for k in sorted(hyp)]
    n = max(len(refs), len(hyps))
    refs.extend([[] for _ in range(n - len(refs))])
    hyps.extend([[] for _ in range(n - len(hyps))])
    cost = np.array([[Levenshtein.distance(a, b) for b in hyps] for a in refs], dtype=int)
    total = int(cost[linear_sum_assignment(cost)].sum())
    row = names.index(speaker)
    possible = []
    for col in range(n):
        remainder = np.delete(np.delete(cost, row, axis=0), col, axis=1)
        assigned = int(cost[row, col])
        if assigned + remainder[linear_sum_assignment(remainder)].sum() == total:
            possible.append(assigned)
    return total, min(possible), max(possible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","bandwidth","predictions","scored","output"):
        parser.add_argument(key,type=Path)
    a = parser.parse_args()
    manifest = {r["session"]:r for r in read_jsonl(a.manifest) if r["dataset"] == "libricss"}
    band = json.loads(a.bandwidth.read_text())
    scored = json.loads(a.scored.read_text())
    sessions = {r["session"]:r for r in scored["sessions"]}
    expected = registered_ids("libricss")
    if (not band["complete"] or not scored["complete"] or len(expected) != 60 or
            any(set(group) != expected for group in (band["meetings"], sessions, manifest))):
        raise ValueError("Use exactly the original 60 meetings")
    rows = []
    for sid, score in sorted(sessions.items()):
        path = a.predictions/(sid+".json")
        if digest(path) != score["sha256"]:
            raise ValueError(f"Changed ASR output {sid}")
        predicted = json.loads(path.read_text())
        wav = Path(manifest[sid]["recordings"][0]["audio_paths"][0])
        annotation = wav.parents[1]/"transcription/meeting_info.txt"
        if digest(annotation) != predicted["reference_sha256"]:
            raise ValueError(f"Changed reference {sid}")
        ref, hyp = defaultdict(list), defaultdict(list)
        with annotation.open() as stream:
            for item in sorted(csv.DictReader(stream, delimiter="\t"), key=lambda r: float(r["start_time"])):
                ref[item["speaker"]].extend(item["transcription"].upper().split())
        for item in sorted(predicted["segments"], key=lambda r: r["start"]):
            hyp[item["speaker"]].extend(item["text"].upper().split())
        acoustics = band["meetings"][sid]
        weak = acoustics["lowest_band_ratio_speaker"]
        if weak != min(acoustics["speakers"], key=lambda k: acoustics["speakers"][k]["high_to_low_db"]):
            raise ValueError("Weak-band speaker selection changed")
        total, low, high = attribution(ref, hyp, weak)
        words = sum(map(len, ref.values()))
        if (words, total) != (score["words"], score["errors"]):
            raise ValueError(f"Word counts differ from independently checked cpWER in {sid}")
        rows.append(dict(session=sid, speaker=weak, words=words, errors=total, selected_words=len(ref[weak]),
                         selected_errors_min=low, selected_errors_max=high, speaker_band_db=acoustics["speakers"][weak]["high_to_low_db"]))
    sums = {k:sum(r[k] for r in rows) for k in ("words","errors","selected_words","selected_errors_min","selected_errors_max")}
    words, errors, selected = sums["words"], sums["errors"], sums["selected_words"]
    low, high = sums["selected_errors_min"], sums["selected_errors_max"]
    result = dict(**sums, corpus_cpwer=errors/words,
                  selected_wer_range=[low/selected, high/selected],
                  other_and_unassigned_wer_range=[(errors-high)/(words-selected),(errors-low)/(words-selected)],
                  selected_contribution_to_corpus_percentage_points=[100*low/words,100*high/words],
                  acoustic_receipt=digest(a.bandwidth), transcript_receipt=digest(a.scored), meetings=rows,
                  scope="Select one source per meeting by original audio spectrum in reference solo intervals. "
                        "Allocate fixed cpWER errors across all minimum-cost speaker assignments. "
                        "Descriptive post-scoring association; neither playback-hardware identity nor a causal explanation.")
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
