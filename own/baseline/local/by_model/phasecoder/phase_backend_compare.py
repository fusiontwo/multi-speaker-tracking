"""Attribute cross-device direction changes using matched room inputs and checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(cpu_path, gpu_path):
    cpu, gpu = [json.loads(p.read_text()) for p in (cpu_path, gpu_path)]
    assert (
        cpu["backend"] == "cpu"
        and gpu["backend"] == "gpu"
        and cpu["weights"] == gpu["weights"]
    )
    modes = ("local", "shared_wave", "shared_features")
    out = {}
    for name in cpu["weights"]:
        per_room = {}
        for room, ref in cpu["rooms"].items():
            device = gpu["rooms"][room]
            assert ref["reference_file_sha"] == device["reference_file_sha"]
            expected = ref["checks"][name]["shared_features"]
            row = {}
            for mode in modes:
                observed = device["checks"][name][mode]
                assert observed["active"] == expected["active"]
                row[mode] = dict(
                    cpu_forced_hits=expected["forced_hits"],
                    gpu_forced_hits=observed["forced_hits"],
                    different_argmax=int(
                        np.count_nonzero(
                            np.array(expected["classes"]) != observed["classes"]
                        )
                    ),
                    different_directions=int(
                        np.count_nonzero(
                            np.array(expected["forced_classes"])
                            != observed["forced_classes"]
                        )
                    ),
                )
            per_room[room] = row
        out[name] = dict(
            rooms=per_room,
            totals={
                mode: {
                    key: sum(r[mode][key] for r in per_room.values())
                    for key in next(iter(per_room.values()))[mode]
                }
                for mode in modes
            },
        )
    return dict(
        weights=cpu["weights"],
        models=out,
        geometry_and_reference_exact=True,
        rooms={
            room: {
                k: v[k]
                for k in (
                    "reference_file_sha",
                    "wave_relative_rms",
                    "feature_wrap_crossings_same_wave",
                    "dc_nyquist_crossings",
                    "shared_wave_magnitude_max_abs_error",
                )
            }
            for room, v in gpu["rooms"].items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "gpu", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(compare(a.cpu, a.gpu), indent=2) + "\n")
