"""Byte-compare replayed measurements and media with the released results."""

from pathlib import Path
import sys
import pandas as pd
from common import HERE, sha


def main():
    replay = Path(sys.argv[1]).resolve()
    assert replay != HERE
    paths = sorted(
        [
            *(HERE / "tables").glob("*"),
            *(HERE / "05_model_complementarity").glob("shared*"),
            HERE / "05_model_complementarity/model_evidence_by_turn.csv.gz",
            HERE / "01_failure_landscape/core_der_by_meeting.csv.gz",
            HERE / "observation_report/main_figures.pdf",
            HERE / "07_compute_tradeoff/random_fixed7_controls.csv.gz",
            HERE / "06_recoverability/overlapping_turn_outcomes.csv.gz",
            HERE / "observation_report/figure_collection.pdf",
            *(HERE / "figures_main").glob("*"),
            *(HERE / "figures_supplementary").glob("*"),
        ]
    )
    rows = []
    for f in paths:
        if not f.is_file():
            continue
        rel = f.relative_to(HERE)
        other = replay / rel
        sig = sha(f)
        new = sha(other)
        if sig != new:
            raise ValueError(f"Different output {rel}")
        rows.append(dict(file=str(rel), sha256=sig, identical=True))
    print(f"{len(rows)} published tables and figure files reproduced byte for byte.")
    if len(sys.argv) > 2:
        pd.DataFrame(rows).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
