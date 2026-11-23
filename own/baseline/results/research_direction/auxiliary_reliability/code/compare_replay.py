"""Compare a fresh run with the archived experiment. Only measured wall times may vary."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from context import OUT, write

TIMING = {"embedding_ms", "acoustic_base_ms", "spatial_ms", "milliseconds"}


def compare(expected, rebuilt):
    a = pd.read_csv(expected, float_precision="round_trip")
    b = pd.read_csv(rebuilt, float_precision="round_trip")
    assert list(a.columns) == list(b.columns) and len(a) == len(b), expected.name
    for key in a:
        if key in TIMING:
            assert np.isfinite(b[key]).all() and (b[key] >= 0).all(), (expected.name, key)
        elif pd.api.types.is_float_dtype(a[key]) or pd.api.types.is_float_dtype(b[key]):
            assert np.allclose(a[key], b[key], rtol=1e-6, atol=1e-7, equal_nan=True), (
                expected.name,
                key,
            )
        else:
            pd.testing.assert_series_equal(a[key], b[key], check_names=False)
    return len(a)


def main(reference):
    assert reference.resolve() != OUT.resolve()
    inputs = sorted(list(reference.glob("*.csv")) + list(reference.glob("*.csv.gz")))
    counts = {p.name: compare(p, OUT / p.name) for p in inputs}
    json_files = [
        "calibration_resolution.json",
        "simulation_reference_inventory.json",
        "wearable_validation.json",
        "validation.json",
    ]
    for name in json_files:
        a = json.loads((reference / name).read_text())
        b = json.loads((OUT / name).read_text())
        if name == "validation.json":
            a.pop("verifier_cost_ms")
            b.pop("verifier_cost_ms")
        assert a == b, name
    figures = sorted((reference / "figures").glob("*"))
    for path in figures:
        assert (OUT / "figures" / path.name).read_bytes() == path.read_bytes(), path.name
    write(
        "replay_comparison.json",
        dict(
            csv_row_counts=counts,
            table_count=len(inputs),
            json_documents=json_files,
            identical_figure_files=len(figures),
            numeric_atol=1e-7,
            numeric_rtol=1e-6,
            timing_fields_excluded=sorted(TIMING),
            replay_runtime_ms=pd.read_csv(OUT / "runtime.csv")
            .groupby("policy")
            .milliseconds.median()
            .to_dict(),
            preserved_reference_runtime_ms=pd.read_csv(reference / "runtime.csv")
            .groupby("policy")
            .milliseconds.median()
            .to_dict(),
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
