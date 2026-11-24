"""Independently score every recovered reference-channel waveform with squared correlation."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from common.file_hash import sha256_file


def signal(path, samples, channels):
    wave, rate = sf.read(path, always_2d=True)
    if rate != 8000 or wave.shape != (samples, channels) or not np.isfinite(wave).all():
        raise ValueError(f"Incorrect 8 kHz signal at {path}")
    return wave[:, 0]


def verify(render_file, results):
    render = json.loads(render_file.read_text())
    previous_file = results / "scores.json"
    previous = json.loads(previous_file.read_text())
    ids = [scene["id"] for scene in render["examples"]]
    if len(set(ids)) != len(ids) or len(ids) != 5 or set(ids) != set(previous["trials"]):
        raise ValueError("Different released example roster")
    if previous["render_sha256"] != sha256_file(render_file):
        raise ValueError("Mixture reconstruction has changed")
    trials = {}
    max_error = 0.0
    for scene in render["examples"]:
        key = scene["id"]
        folder = results / key
        original = previous["trials"][key]
        marker = folder / "run.json"
        run = json.loads(marker.read_text())
        expected = dict(session=key, channels=[0, 2, 4], source_count_provenance="oracle",
                        num_sources=2, start=0., steps=400, trials=5, trial_start=0,
                        recipe="official_code", deterministic_backend=True, prior_parameter_graph="release",
                        upstream_commit="750ac2b7c75458f4ca5bad203dafda528f575e55",
                        checkpoint_sha256="34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24")
        if any(run[k] != v for k, v in expected.items()) or sha256_file(marker) != original["run_sha256"]:
            raise ValueError(f"Unverified sampler or weights for {key}")
        files = scene["generated"]
        if any(sha256_file(f["path"]) != f["sha256"] for f in files.values()):
            raise ValueError(f"Incorrect reconstructed reference at {key}")
        n = scene["samples"]
        refs = np.stack([signal(files[f"early_{i}"]["path"], n, 6) +
                         signal(files[f"tail_{i}"]["path"], n, 6) for i in range(2)])
        refs -= refs.mean(axis=1, keepdims=True)
        if len(run["measurements"]) != 5 or len(original["trials"]) != 5:
            raise ValueError("Missing a prespecified trial")
        trials[key] = []
        for i, (measurement, other) in enumerate(zip(run["measurements"], original["trials"], strict=True)):
            if (measurement["trial"], measurement["seed"], other["trial"]) != (i, 2026+i, i):
                raise ValueError("Trial or seed mismatch")
            outputs = [folder / f"trial{i}_reference_s{j}.wav" for j in range(2)]
            if [sha256_file(p) for p in outputs] != other["predictions"]:
                raise ValueError("Separated output hash mismatch")
            estimates = np.stack([signal(p, n, 1) for p in outputs])
            estimates -= estimates.mean(axis=1, keepdims=True)
            # For centered signals, SI-SDR equals 10 log10(r² / (1-r²)).
            corr2 = (refs @ estimates.T)**2 / np.outer((refs**2).sum(axis=1), (estimates**2).sum(axis=1))
            pairs = 10*np.log10(corr2/(1-corr2))
            if not np.isfinite(pairs).all():
                raise ValueError("Degenerate reference or estimate")
            permutation = max(itertools.permutations(range(2)), key=lambda perm: pairs[[0, 1], perm].sum())
            values = pairs[[0, 1], permutation]
            difference = float(np.max(np.abs(values - np.asarray(other["si_sdr_db"]))))
            if list(permutation) != other["assignment"] or difference > 1e-7:
                raise ValueError(f"Independent assignment or SI-SDR differs for {key} trial {i}")
            max_error = max(max_error, difference)
            trials[key].append(dict(seed=measurement["seed"], assignment=permutation, si_sdr_db=values.tolist()))
    scene_trial_scores = np.array([[np.mean(row["si_sdr_db"]) for row in rows] for rows in trials.values()])
    average = float(scene_trial_scores.mean())
    if abs(average-previous["mean_si_sdr_db"]) > 1e-7:
        raise ValueError("Aggregation differs")
    return dict(scenes=5, scored_trials=25, target_images=50, original_table_scenes=1332,
                mean_si_sdr_db=average, mean_within_scene_std_ddof0_db=float(scene_trial_scores.std(axis=1).mean()),
                mean_within_scene_std_ddof1_db=float(scene_trial_scores.std(axis=1, ddof=1).mean()),
                largest_source_difference_db=max_error, trials=trials,
                original_scores_sha256=sha256_file(previous_file), render_sha256=sha256_file(render_file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = verify(args.render, args.results)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
