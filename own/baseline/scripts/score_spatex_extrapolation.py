"""Check each measured scene and pool the balanced nine/ten-microphone Table 2 condition."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

from common.file_hash import sha256_file
from scripts.verify_spatex_samples import METRIC, details

PUBLISHED = {"matched": 15.04, "unmatched": 15.98}


def cohort(folder, manifests, geometry, channels):
    name = f"{geometry}_{channels}mic"
    receipt = folder / (name + "_scores.json")
    score = json.loads(receipt.read_text())
    path = Path("details") / "seg_2s" / name / "spatex_variable" / "per_sample.csv"
    manifest = manifests / (name + "_inputs.json")
    if (score["channels"] != channels or score["samples"] != 500
            or sha256_file(manifest) != score["input_manifest_sha256"]
            or sha256_file(folder / path) != score["per_sample_sha256"]):
        raise ValueError(f"Changed {name} score or waveform manifest")
    _, values = details(folder, name, dict(subset=name, per_sample_csv=path,
                       num_samples=score["samples"], aggregate_metrics=score["metrics"]))
    with (folder / path).open() as stream:
        if any(float(row["n_valid_mics"]) != channels for row in csv.DictReader(stream)):
            raise ValueError(f"Per-sample microphone count changed in {name}")
    return values, dict(samples=len(values), ref_mic_mean_db=fmean(values.values()),
                        device=score["device"], batch=score["batch"], seed=score["seed"],
                        checkpoint_sha256=score["source_checkpoint_sha256"], receipt_sha256=sha256_file(receipt),
                        inputs_sha256=score["input_manifest_sha256"], csv_sha256=score["per_sample_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scores", "input_manifests", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--geometry", choices=PUBLISHED, required=True)
    parser.add_argument("--channels", type=int, choices=(9, 10), nargs="+", default=[9, 10])
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    if len(set(args.channels)) != len(args.channels):
        parser.error("Duplicate microphone count")
    groups = {}
    individual = []
    for channels in sorted(args.channels):
        scores, row = cohort(args.scores, args.input_manifests, args.geometry, channels)
        if args.repeat:
            repeated, second = cohort(args.repeat, args.input_manifests, args.geometry, channels)
            if any(second[k] != row[k] for k in ("checkpoint_sha256", "inputs_sha256", "seed")):
                raise ValueError("Independent run uses a different model or input")
            gaps = [abs(scores[k] - repeated[k]) for k in scores]
            row.update(repeat=second, exact_scenes=gaps.count(0.), max_absolute_difference_db=max(gaps))
        individual.extend(scores.values())
        groups[channels] = row
    if len({v["checkpoint_sha256"] for v in groups.values()}) != 1:
        raise ValueError("Different checkpoints in the same geometry condition")
    result = dict(geometry=args.geometry, metric=METRIC, cohorts=groups, samples=len(individual),
                  local_regeneration=True, reference_mic_si_snri_db=fmean(individual),
                  balanced_paper_cohort_count_met=set(groups) == {9, 10})
    if result["balanced_paper_cohort_count_met"]:
        result.update(paper_db=PUBLISHED[args.geometry], delta_db=fmean(individual)-PUBLISHED[args.geometry])
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
