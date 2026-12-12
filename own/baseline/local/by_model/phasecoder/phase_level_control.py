"""Isolate broadband level on paired waveforms, preserving phase, geometry and SNR."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_measured_eval import measured, eval_models
from phase_reverb_ladder import examples, fingerprint, wave_stats
import numpy as np


def shifted(dataset, multiplier, domain):
    for wave, coords, original in dataset:
        if domain == "synthetic" and original["stage"] != "full":
            continue
        result = (wave * np.float32(multiplier)).astype("f4")
        yield (
            result,
            coords,
            dict(
                original,
                stage=domain,
                original_stage=original["stage"],
                gain_db=20 * np.log10(multiplier),
                original_wave=original["wave_sha256"],
                wave_sha256=fingerprint(result),
                **wave_stats(result, coords),
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("sofa_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    d = args.folder
    domains = json.loads((d / "domains.json").read_text())["domains"]
    # Use one gain for each entire domain, fixed by the independent fixture medians.
    ratio = domains["ladder_full"]["rms"] / domains["measured_dechorate"]["rms"]
    paths = {
        "clean": d / "transfer/weights-12288.npz",
        "noisy": d / "noisy/weights-4096.npz",
    }
    # Different microphone counts require separate feature batches.
    synthetic = shifted(examples(), 1 / ratio, "synthetic")
    real = shifted(
        measured(args.sofa_cache, d / "dechorate-manifest.json"), ratio, "measured"
    )
    eval_models(
        args.output / "measured-native",
        measured(args.sofa_cache, d / "dechorate-manifest.json"),
        paths,
    )
    eval_models(args.output / "synthetic", synthetic, paths, original=True)
    eval_models(args.output / "measured", real, paths, original=True)


if __name__ == "__main__":
    main()
