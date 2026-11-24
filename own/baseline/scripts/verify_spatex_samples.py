"""Recompute the reference-microphone means and compare re-inference by released scene identity."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

from common.file_hash import sha256_file

METRIC = "reference_scale_invariant_signal_noise_ratio_i"
PUBLISHED = {"1_4ch_fixed": 12.90, "3_var_match": 14.23, "4_var_unmatch": 13.82}


def details(directory, subset, entry):
    path = directory / entry["per_sample_csv"]
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {f"{i:06d}" for i in range(500)}
    if (entry["subset"] != subset or entry["num_samples"] != len(rows) or len(rows) != 500
            or {r["sample_id"] for r in rows} != expected):
        raise ValueError(f"Different test roster for {subset}")
    metrics = {}
    for row in rows:
        sid = row["sample_id"]
        value = float(row[METRIC])
        if (row["sample_key"] != f"{subset}/{sid}" or row["scene_id"] != sid
                or row["subset"] != subset or not math.isfinite(value)):
            raise ValueError(f"Different scene or invalid score for {sid}")
        metrics[sid] = value
    if not math.isclose(fmean(metrics.values()), entry["aggregate_metrics"][METRIC], rel_tol=0, abs_tol=1e-5):
        raise ValueError(f"Reference-microphone mean differs from reported score for {subset}")
    return path, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original","repeat","audio","output"):
        parser.add_argument(key,type=Path)
    a = parser.parse_args()
    def entries(root):
        rows = json.loads((root/"manifest.json").read_text())["entries"]
        grouped = {r["subset"]:r for r in rows}
        if len(grouped) != len(rows):
            raise ValueError("Duplicate condition")
        return grouped
    first, second = entries(a.original), entries(a.repeat)
    if first.keys() != PUBLISHED.keys() or not second or not second.keys() <= first.keys():
        raise ValueError("Unexpected condition list")
    report = {}
    for name, paper in PUBLISHED.items():
        original, values = details(a.original,name,first[name])
        data = a.audio/"seg_2s"/name
        waveforms = {}
        for sid in sorted(values):
            waveforms[sid] = {kind:sha256_file(data/kind/(sid+ext)) for kind,ext in
                              (("mixture",".wav"),("target",".wav"),("enrollment",".wav"),("meta",".json"))}
        checkpoint = sha256_file(first[name]["checkpoint"])
        result = dict(original_reference_mic_si_snri_db=fmean(values.values()), paper_db=paper,
                      delta_db=fmean(values.values())-paper, samples=len(values), checkpoint_sha256=checkpoint,
                      csv_sha256=sha256_file(original), input_sha256=waveforms)
        if name in second:
            repeat, other = details(a.repeat,name,second[name])
            if sha256_file(second[name]["checkpoint"]) != checkpoint:
                raise ValueError(f"Different checkpoint for {name}")
            delta = [abs(values[k]-other[k]) for k in values]
            result.update(repeat_reference_mic_si_snri_db=fmean(other.values()), equal_samples=delta.count(0.),
                          max_absolute_delta_db=max(delta), repeat_csv_sha256=sha256_file(repeat))
        report[name] = result
    with a.output.open("x") as f:
        json.dump(dict(conditions=report, metric=METRIC, all_repeat_conditions=second.keys()==first.keys(),
                       scope="Re-inference uses the same regenerated test corpus. These waveform hashes identify the local draw."),f,indent=2)


if __name__ == "__main__":
    main()
