"""Score each frozen AMI input of the DOVER-Lap release against its bundled reference."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from evaluation.io import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scorer", type=Path, default=Path("vendor/dscore/score.py"))
    args = parser.parse_args()
    ref = args.directory / "ref_rttm_test"
    roster = set(
        json.loads(Path("configs/ami_test_roster.json").read_text())["sessions"]
    )
    expected = {k + ".Mix-Headset" for k in roster}
    files = {
        "vb": ("rttm_test_vb", 21.5),
        "sc": ("rttm_test_sc", 23.6),
        "rpn": ("rttm_test_rpn", 25.5),
        "fusion": ("rttm_dl_test", 20.5),
    }
    for p in [ref, *(args.directory / name for name, _ in files.values())]:
        if {
            line.split()[1] for line in p.read_text().splitlines() if line.strip()
        } != expected:
            raise ValueError(f"AMI roster mismatch: {p}")
    rows = {}
    for key, (name, published) in files.items():
        f = args.directory / name
        cmd = [
            sys.executable,
            str(args.scorer),
            "-r",
            str(ref),
            "-s",
            str(f),
            "--collar",
            "0",
            "--n_digits",
            "4",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        overall = next(
            line.split()
            for line in result.stdout.splitlines()
            if line.strip().startswith("*** OVERALL ***")
        )
        der, jer = map(float, overall[3:5])
        rows[key] = dict(
            sha256=digest(f),
            DER_pct=der,
            JER_pct=jer,
            published_DER_pct=published,
            delta_pp=der - published,
        )
    with args.output.open("x") as handle:
        json.dump(
            dict(
                sessions=sorted(expected),
                reference_sha256=digest(ref),
                scorer_sha256=digest(args.scorer),
                collar=0,
                score_overlap=True,
                uem="dscore default joint file extent",
                inputs_and_fusion=rows,
                scope="archived inputs and exact fused RTTM",
                input_oracles_from_paper={
                    "vb": "oracle SAD",
                    "sc": "oracle SAD",
                    "rpn": "oracle SAD and count for k-means",
                },
            ),
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
