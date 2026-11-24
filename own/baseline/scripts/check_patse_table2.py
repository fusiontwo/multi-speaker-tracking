"""Check whether the original Table 2 cell WERs can pool to its reported overall WER."""
import argparse
from collections import Counter
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path
import re
import subprocess

from baselines.patse.transcribe import tokens
from common.file_hash import sha256_file
from scripts.replay_patse_corpus import DATA, corpus

OVERLAPS = ("0-25", "25-50", "50-75", "75-100")
ANGLES = (15, 45, 90, 120)


def cell_errors(rate, words):
    # An integer numerator must round to the printed one-decimal percentage.
    ceil = lambda n: int(n.to_integral_value(rounding=ROUND_CEILING))
    return ceil((rate-Decimal(".05"))*words/100), ceil((rate+Decimal(".05"))*words/100)-1


def derive(snapshot, pdf):
    text = subprocess.check_output(["pdftotext", "-raw", str(pdf), "-"], text=True)
    table = text.split("Table 2: WER (%)", 1)[1].split("PATSE\nScratch ", 1)[1]
    first, second = table.splitlines()[:2]
    if not second.startswith("PT+FT "):
        raise ValueError("Unexpected publisher table structure")
    rates = {}
    for name, line in (("scratch", first), ("pretrained_finetuned", second)):
        values = list(map(Decimal, re.findall(r"\b\d+\.\d+\b", line)))
        if len(values) != 17:
            raise ValueError("Expected sixteen condition values and an overall WER")
        rates[name] = values
    files, groups = corpus(snapshot)
    word_counts = Counter()
    recording_counts = Counter()
    originals = set()
    for path, targets in groups.items():
        location = targets[0]["location"]
        angles = list(map(int, location.removeprefix("doa_").split("-")))
        angle = min(abs((a-b+180)%360-180) for i,a in enumerate(angles) for b in angles[i+1:])
        condition = (angle, targets[0]["session_key"].split("_ovlp_")[1].split("_")[0])
        recording_counts[condition] += 1
        for target in targets:
            ref = target["asr_label_path"]
            if target["recorded_path"] != path or sha256_file(DATA/ref) != files[ref]["sha256"]:
                raise ValueError("Wrong recording or original target annotation")
            originals.add(ref)
            word_counts[condition] += len(tokens((DATA/ref).read_text()))
    order = [(a,o) for a in ANGLES for o in OVERLAPS]
    if set(order) != set(word_counts) or len(groups) != 456 or len(originals) != 285:
        raise ValueError("Different release conditions or target list")
    total = sum(word_counts.values())
    results = {}
    for name, values in rates.items():
        rows = []
        for cell, rate in zip(order, values[:-1], strict=True):
            lo, hi = cell_errors(rate, word_counts[cell])
            if lo>hi:
                raise ValueError("No integral numerator consistent with the printed WER")
            rows.append(dict(angle=cell[0], overlap=cell[1], recordings=recording_counts[cell],
                             words=word_counts[cell], published_WER_percent=float(rate), compatible_errors=[lo,hi]))
        lo, hi = (sum(row["compatible_errors"][i] for row in rows) for i in (0,1))
        overall_lo, overall_hi = cell_errors(values[-1], total)
        results[name] = dict(published_overall_percent=float(values[-1]), cells=rows,
                             equal_cell_mean_percent=float(sum(values[:-1])/16),
                             pooled_percent_interval=[100*lo/total, 100*hi/total],
                             compatible_pooled_error_counts=[lo,hi],
                             counts_for_printed_overall=[overall_lo,overall_hi],
                             compatible_with_pooled_word_denominator=max(lo,overall_lo)<=min(hi,overall_hi))
    return dict(pdf_sha256=sha256_file(pdf), snapshot_sha256=sha256_file(snapshot), index_sha256=files["test.csv"]["sha256"],
                recordings=len(groups), target_streams=sum(map(len, groups.values())), unique_target_texts=len(originals),
                words=total, rows=results, scope="Source-table arithmetic only. Original public transcript words and "
                "the four named placement conditions, with repeated recordings included as independent placements. "
                "This does not identify the authors' text normalizer or create decoded predictions.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("snapshot", "pdf", "output"):
        p.add_argument(arg, type=Path)
    a=p.parse_args()
    report=derive(a.snapshot,a.pdf)
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(report["recordings"],report["words"],{k:{n:v for n,v in r.items() if n!="cells"} for k,r in report["rows"].items()})
