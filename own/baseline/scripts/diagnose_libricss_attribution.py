"""Measure the effect of changing only utterance speaker labels on frozen LibriCSS ASR outputs."""
import argparse
import csv
import json
from pathlib import Path

from meeteval.io.seglst import SegLST
from meeteval.wer.wer import di_cp
from evaluation.io import digest
from evaluation.rebuild.benchmark import registered_ids
from scripts.reproduce_libricss_gss import independent_counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "predictions", "corpus_score", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    roster = registered_ids("libricss")
    scored = json.loads(a.corpus_score.read_text())
    corpus = {r["session"]: r for r in scored["sessions"]}
    audio = {r["session"]:Path(r["recordings"][0]["audio_paths"][0])
             for r in map(json.loads,a.manifest.read_text().splitlines()) if r["dataset"] == "libricss"}
    if len(roster) != 60 or roster != corpus.keys() or roster != audio.keys() or len(scored["sessions"]) != 60:
        raise ValueError("Incomplete LibriCSS evaluation")
    result = {}
    for sid in sorted(roster):
        path = a.predictions / (sid + ".json")
        if digest(path) != corpus[sid]["sha256"]:
            raise ValueError(f"ASR output changed for {sid}")
        hyp = json.loads(path.read_text())
        transcript = audio[sid].parents[1] / "transcription/meeting_info.txt"
        if digest(transcript) != hyp["reference_sha256"]:
            raise ValueError(f"Reference changed for {sid}")
        with transcript.open() as f:
            ref = sorted(csv.DictReader(f, delimiter="\t"), key=lambda r: float(r["start_time"]))
        ref_rows = SegLST([dict(segment_index=i,speaker=r["speaker"],words=r["transcription"].upper())
                           for i,r in enumerate(ref)])
        segments = sorted(hyp["segments"],key=lambda r:r["start"])
        hyp_rows = SegLST([dict(segment_index=i,speaker=r["speaker"],words=r["text"].upper())
                           for i,r in enumerate(segments)])
        er = di_cp.greedy_di_cp_word_error_rate(ref_rows,hyp_rows,reference_sort=False,hypothesis_sort=False)
        reassigned = [dict(r,speaker=speaker) for r,speaker in zip(segments,er.assignment,strict=True)]
        words, errors, floor = independent_counts(transcript,reassigned)
        if not (words == er.length == corpus[sid]["words"] and errors == er.errors
                and floor == corpus[sid]["lexical_error_lower_bound"] <= errors <= corpus[sid]["errors"]):
            raise ValueError(f"Different denominator, token stream or edit costs for {sid}")
        result[sid] = dict(words=words, original_errors=corpus[sid]["errors"], reassigned_errors=errors,
                           lexical_floor=floor, reference_sha256=digest(transcript), hypothesis_sha256=digest(path),
                           scoring_assignment=list(er.assignment))
    totals = {k:sum(row[k] for row in result.values()) for k in ("words","original_errors","reassigned_errors","lexical_floor")}
    with a.output.open("x") as f:
        json.dump(dict(**totals, sessions=result, scorer_sha256=digest(di_cp.__file__), input_score_sha256=digest(a.corpus_score),
            scope="Evaluation-only greedy speaker reassignment using true transcripts. Feasible error count at fixed words and segments, not an exact minimum or a blind system prediction."),f,indent=2)


if __name__ == "__main__":
    main()
