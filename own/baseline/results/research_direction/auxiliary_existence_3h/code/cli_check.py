"""Exercise both public waveform interfaces against the archived blind predictions."""

import io
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import soundfile as sf

from auxlib import BASE, FS, MODES, OUT, ROOT, TMP, read, save, stable


def run_cli(arguments, key, stored):
    command = [sys.executable, str(ROOT / "code" / "verify_aux.py"), *map(str, arguments)]
    result = json.loads(subprocess.check_output(command, text=True))["policies"]
    assert set(result) == set(MODES)
    saved = stored.loc[key]
    errors = []
    for mode in MODES:
        assert result[mode]["decision"] == saved.at[mode, "decision"]
        errors.append(abs(result[mode]["score"] - saved.at[mode, "score"]))
    assert max(errors) < 1e-6
    return dict(id=key, policy_scores=result, largest_score_difference=max(errors))


def main():
    candidates = pd.read_csv(OUT / "anchors.csv")
    recordings = read(OUT / "recordings.json")
    reference = pd.read_csv(OUT / "predictions.csv").set_index(["id", "policy"])
    eligible = candidates[
        candidates.extra_models & candidates.purged_keep & (candidates.split == "test")
    ]
    # Select by the blinded candidate ID, before reading any score or label.
    case = eligible.loc[eligible.candidate.map(stable).sort_values().index[0]]
    checks = []
    with TemporaryDirectory(dir=TMP) as directory:
        folder = Path(directory)
        native_input = eligible[eligible.candidate == case.candidate]
        native_input.to_csv(folder / "anchors.csv", index=False)
        save(folder / "recordings.json", {case.session: recordings[case.session]})
        command = [str(BASE / ".venv-gpu/bin/python"), str(ROOT / "code/model_pairs.py")]
        packet = subprocess.check_output(command, env={**os.environ, "AUX_EXISTENCE_OUT": str(folder)})
        size = struct.unpack("<Q", packet[:8])[0]
        assert size == len(packet) - 8
        with np.load(io.BytesIO(packet[8:])) as values:
            assert values["session"].item() == case.session and values["blocks"].tolist() == [case.block]
            for model, field in [("SpatialNet", "spatial"), ("MCA-local", "mc")]:
                primary = folder / "primary.wav"
                auxiliary = folder / "auxiliary.wav"
                y = values[field][0]
                sf.write(primary, y[0], FS, subtype="FLOAT")
                sf.write(auxiliary, y[1], FS, subtype="FLOAT")
                checks.append(
                    run_cli(
                        [
                            "--array",
                            *recordings[case.session]["raw"],
                            "--block",
                            case.block,
                            "--primary",
                            primary,
                            "--auxiliary",
                            auxiliary,
                            "--output-block",
                            0,
                        ],
                        case.candidate + "|" + model,
                        reference,
                    )
                )
    foreign = candidates[candidates.dataset == "notsofar"]
    other = foreign.loc[foreign.candidate.map(stable).sort_values().index[0]]
    checks.append(
        run_cli(
            ["--array", *recordings[other.session]["raw"], "--block", other.block, "--directional"],
            other.candidate + "|directional",
            reference,
        )
    )
    save(
        OUT / "cli_validation.json",
        dict(checks=checks, largest_score_difference=max(r["largest_score_difference"] for r in checks)),
    )


if __name__ == "__main__":
    main()
