"""Compare fixed physical lag errors to every released author per-scene variable-array result."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
import subprocess

here = Path(__file__).resolve().parent
root = here.parents[1]


def compare(precision="cuda-fp32"):
    release = json.loads((root/"evidence/inputs/spatex-official-20261202.json").read_bytes())
    results = {}
    for subset, source in release["per_scene_vs_authors"].items():
        raw = subprocess.check_output(["git","-C",str(root/".artifacts/src/spatex"),"show",source["author_csv"]])
        assert hashlib.sha256(raw).hexdigest() == source["author_csv_sha256"]
        authors = {r["sample_id"]:r for r in csv.DictReader(io.StringIO(raw.decode()))}
        assert len(authors) == 500
        files = (here/"spatex-inverse"/precision).glob(f"{subset}-*.json")
        observations = {s["uid"]:s for file in files for s in json.loads(file.read_bytes())["scenes"]}
        assert observations.keys() == authors.keys()
        conditions = {}
        for batch in ("b1","batched"):
            for mode in ("native","projected"):
                errors = {}
                signed_means = []
                for uid, author in authors.items():
                    run = observations[uid][batch]
                    pairs = math.comb(int(author["n_valid_mics"]),2)
                    assert pairs == len(run["truth"]) == len(run[mode]["lag"])
                    # Each unit is one sample of lag error in one microphone pair.
                    # The archive exports the mean in microseconds at 8 kHz.
                    counts = float(author["delta_ITD_gccphat_mean"]) * pairs / 125
                    assert abs(round(counts) - counts) < 0.001
                    measured = sum(abs(x-y) for x,y in zip(run[mode]["lag"],run["truth"],strict=True))
                    delta = measured - round(counts)
                    if delta:
                        errors[uid] = delta
                    signed_means.append(delta*125/pairs)
                conditions[f"{batch}_{mode}"] = dict(identical_scene_lag_error_sums=500-len(errors),
                    signed_difference_us=mean(signed_means),differing_scene_lag_error_sums=errors)
        results[subset] = dict(author_csv=source["author_csv"],sha256=source["author_csv_sha256"],
                               comparisons=conditions)
    return results


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--precision",choices=("cuda-fp32","cuda-amp"),default="cuda-fp32")
    print(json.dumps(compare(parser.parse_args().precision),indent=1))
