"""Score aligned source images using optimal two-speaker SI-SDR on every specified trial."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import soundfile as sf

from evaluation.io import digest
from evaluation.metrics import si_sdr


def score(references, mixture, estimates):
    pairs = np.array([[si_sdr(r, e) for e in estimates] for r in references])
    sources, outputs = linear_sum_assignment(-pairs)
    values = pairs[sources, outputs]
    return dict(assignment=outputs.tolist(), si_sdr_db=values.tolist(),
                mean_db=float(values.mean()), mixture_db=[si_sdr(r, mixture) for r in references])


def run(args):
    report = {}
    if args.predictions:
        recipes = set()
        inputs = Path("results/metrics/independent_audit/arraydps")
        for sid in ("scene0", "scene1", "scene2"):
            scene = args.predictions / sid
            with np.load(inputs / sid / "truth.npz") as truth:
                refs = truth["ref"]
            mix, sr = sf.read(inputs / sid / "input.wav", always_2d=True)
            run = json.loads((scene / "run.json").read_text())
            if (run["session"], run["steps"], run["trials"], sr) != (sid, 400, 1, 8000):
                raise ValueError(f"Unexpected local inference protocol in {sid}")
            recipes.add(run["recipe"])
            files = [scene / f"trial0_reference_s{i}.wav" for i in (0, 1)]
            estimates = [wave(p, sr) for p in files]
            report[sid] = dict(trials=[score(refs, mix[:, 0], estimates)], input_sha256=digest(inputs / sid / "input.wav"),
                               reference_sha256=digest(inputs / sid / "truth.npz"), run_sha256=digest(scene / "run.json"),
                               prediction_sha256=[digest(p) for p in files], channels=mix.shape[1])
        if len(recipes) != 1:
            raise ValueError("Different samplers across the three mixtures")
        scope = f"Fresh {recipes.pop()} inference, three local synthetic mixtures, supplied two-speaker count, one trial each"
    else:
        base = Path("data_external/arraydps_author_examples/demo_results")
        for path in sorted((base / "mixture/smswsj").glob("*.wav")):
            sid = path.stem
            mix, sr = sf.read(path, always_2d=True)
            gold = [base / "clean/smswsj" / sid / n for n in ("s1.wav", "s2.wav")]
            refs = [wave(p, sr) for p in gold]
            trials, hashes = [], []
            directory = base / "arraydps/3ch_smswsj" / sid
            for folder in sorted(directory.glob("trial_*")):
                files = [folder / n for n in ("s1.wav", "s2.wav")]
                trials.append(score(refs, mix[:, 0], [wave(p, sr) for p in files]))
                hashes.append([digest(p) for p in files])
            if not trials:
                raise ValueError(f"No reference-channel estimates in {sid}")
            report[sid] = dict(channels=mix.shape[1], rate=sr, trials=trials, input_sha256=digest(path),
                               reference_sha256=[digest(p) for p in gold], prediction_sha256=hashes)
        if len(report) != 5:
            raise ValueError("Unexpected public examples")
        scope = "Rescored author-selected published waveforms. Downloadable mixture WAVs contain one channel."
    averages = [np.mean([t["mean_db"] for t in row["trials"]]) for row in report.values()]
    baseline = np.mean([np.mean(row["trials"][0]["mixture_db"]) for row in report.values()])
    return dict(scope=scope, scenes=report, mixture_si_sdr_db=float(baseline),
                si_sdr_db=float(np.mean(averages)), si_sdri_db=float(np.mean(averages)-baseline))


def wave(path, rate):
    data, sr = sf.read(path)
    if data.ndim != 1 or sr != rate:
        raise ValueError(f"Expected aligned mono image at mixture rate in {path}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    report = run(args)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
