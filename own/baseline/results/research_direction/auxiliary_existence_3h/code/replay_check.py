"""Compare a clean rebuild with the archived run, excluding time measurements and publication metadata."""

import argparse
from pathlib import Path

import pandas as pd

from auxlib import OUT, read, save


def table(folder, file, keys):
    return pd.read_csv(folder / file, float_precision="round_trip").set_index(keys).sort_index()


def compare(reference, rebuilt):
    results = {}
    cases = [
        ("anchors.csv", ["candidate"], []),
        ("labels.csv", ["id"], []),
        ("features.csv", ["id"], ["acoustic_base_ms", "embedding_ms", "spatial_ms"]),
        ("predictions.csv", ["id", "policy"], ["additional_feature_ms"]),
        ("calibration.csv", ["policy"], []),
        ("comparison.csv", ["model", "policy", "split", "cohort"], []),
        ("quiet_predictions.csv", ["candidate", "policy"], []),
        ("label_controls.csv", ["session", "trial", "condition"], []),
        (
            "paired_sources.csv.gz",
            ["session", "trial", "policy", "label"],
            ["acoustic_base_ms", "embedding_ms", "spatial_ms"],
        ),
    ]
    for name, keys, omit in cases:
        left = table(reference, name, keys).drop(columns=omit)
        right = table(rebuilt, name, keys).drop(columns=omit)
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-6, atol=1e-7)
        numeric = left.select_dtypes(include="number").columns
        error = (left[numeric] - right[numeric]).abs().max().max() if len(numeric) else 0
        results[name] = dict(
            rows=len(left), max_numeric_abs_error=float(error) if pd.notna(error) else 0.0
        )
    assert read(reference / "model_parity.json") == read(rebuilt / "model_parity.json")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    reference = parser.parse_args().reference.resolve()
    if reference == OUT.resolve():
        raise ValueError("Compare against a separate reconstruction.")
    save(OUT / "replay_comparison.json", dict(reference=str(reference), tables=compare(reference, OUT)))
