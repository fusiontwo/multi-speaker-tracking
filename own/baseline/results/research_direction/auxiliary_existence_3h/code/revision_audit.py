"""Prove the source-share correction on every row against the version committed before the correction."""

from io import BytesIO
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from auxlib import OUT, ROOT, save

INITIAL = "d342fdda05a464141badc65463a9be3e809b6b01"


def initial_csv(name):
    top = Path(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    relative = (ROOT / name).relative_to(top)
    contents = subprocess.check_output(["git", "-C", str(top), "show", f"{INITIAL}:{relative}"])
    return pd.read_csv(BytesIO(contents), float_precision="round_trip")


def main():
    output = {"original_git_commit": INITIAL, "tables": {}}
    for name, index in [("labels.csv", ["id"]), ("quiet_controls.csv", ["candidate"])]:
        old = initial_csv(name).set_index(index).sort_index()
        new = pd.read_csv(OUT / name, float_precision="round_trip").set_index(index).sort_index()
        info = {"rows": len(old), "unchanged_labels": int((new.label == old.label).sum())}
        shares = ["primary_source_share", "aux_source_share"]
        for column in shares:
            changed = old[column] < 0
            assert (old.loc[changed, "label"] == "UNVERIFIABLE").all()
            assert np.allclose(new[column], old[column].clip(lower=0), equal_nan=True)
            info[column + "_bounded"] = int(changed.sum())
        pd.testing.assert_frame_equal(
            old.drop(columns=shares), new.drop(columns=shares), check_exact=False, rtol=1e-7, atol=1e-8
        )
        output["tables"][name] = info
    old = initial_csv("predictions.csv").set_index(["policy", "id"]).sort_index()
    new = (
        pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
        .set_index(["policy", "id"])
        .sort_index()
    )
    assert old.index.equals(new.index) and old.decision.equals(new.decision)
    score_error = float((old.score - new.score).abs().max())
    assert score_error < 1e-10
    baseline = (
        initial_csv("comparison.csv")
        .sort_values(["model", "cohort", "split", "policy"])
        .reset_index(drop=True)
    )
    current = (
        pd.read_csv(OUT / "comparison.csv")
        .sort_values(["model", "cohort", "split", "policy"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(baseline, current, check_exact=False, rtol=1e-9, atol=1e-10)
    save(
        OUT / "revision_validation.json",
        dict(
            **output,
            same_decisions=len(new),
            largest_score_difference=score_error,
            same_comparison_rows=len(baseline),
            changes="Nonpositive unique-power shares now have a zero numerator. This changes diagnostic fields on unverifiable rows only.",
        ),
    )


if __name__ == "__main__":
    main()
