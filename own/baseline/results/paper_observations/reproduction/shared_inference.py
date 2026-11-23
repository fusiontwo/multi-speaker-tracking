"""Frozen waveform and azimuth probes on the already registered NOTSOFAR clips."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
SUBSET = [1, 2, 4, 5]
GEOMETRY = ROOT / "results/metrics/phasecoder_probe_all_test/geometry.json"
WEIGHT = ROOT / "results/metrics/four_model_validation/patse/rooms_77.pt"


def signature(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def worker(stage, folder):
    xyz = np.asarray(json.loads(GEOMETRY.read_text())["positions_m"])[SUBSET]
    if stage == "patse":
        import torch
        from baselines.patse.supervised_inference import load_supervised
        from experiments.four_patse_transfer import extraction

        model, _ = load_supervised(WEIGHT, "cuda")
        targets = xyz.mean(0) + [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
    else:
        from baselines.phasecoder.extractor import PhaseCoderExtractor

        model = PhaseCoderExtractor()
        assert model.checkpoint_sha256 == "6e73fdfced023634bdf84064fd15bbd251f3d5faaab2ab2214a29b820eb2478e"
    for file in sorted(folder.glob("input*.npy")):
        x = np.load(file)[:, SUBSET]
        key = file.stem.removeprefix("input")
        if stage == "patse":
            y = extraction(model, x.T, xyz, targets)
            assert y.shape == (2, len(x)) and np.isfinite(y).all()
            np.save(folder / f"streams{key}.npy", y)
        else:
            rows = []
            for name, gain in [("raw", 1.0), ("peak", 0.9 / float(np.abs(x).max()))]:
                p = model.extract(x * gain, 16000, xyz, batch_size=8)
                for start, vec in zip(p["start_sample"], p["azimuth"], strict=True):
                    rows.append(
                        dict(
                            profile=name,
                            gain=gain,
                            start_sample=int(start),
                            azimuth_bin=int(np.argmax(vec)),
                            no_source_probability=float(vec[-1]),
                        )
                    )
            (folder / f"phase{key}.json").write_text(json.dumps(rows))


def main():
    from common import MET, OLD, MAN, read, lines, sha, js
    from evaluation.io import load_audio
    from experiments.reanalysis.matched import ASR, recognize
    from faster_whisper import WhisperModel

    pred = MET / "independent_audit/arraydps/meetings/protocol.json"
    geometry = read(GEOMETRY)
    assert sha(ROOT / "vendor/notsofar_challenge/utils/mic_array_model.py") == geometry["source_sha256"]
    assert sha(WEIGHT) == "485ea58d863d99ebd5751eb623d19d633fc8c902827ed4241b9c586e2e74b937"
    manifest = {s["session"]: s for s in lines(MAN) if s["dataset"] == "notsofar"}
    plan = read(pred)
    cases = {i: c for i, c in enumerate(plan["cases"]) if c["dataset"] == "notsofar"}
    assert len(cases) == 18 and sha(ASR / "model.bin") == plan["asr"]
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        folder = Path(tmp)
        receipts = {}
        for i, c in cases.items():
            rec = next(r for r in manifest[c["session"]]["recordings"] if r["recording"] == c["recording"])
            x, rate = load_audio(rec, c["start"], c["start"] + c["duration"])
            expected = read(OLD / "matched" / f"{i:02}_spatial.json")
            assert rate == 16000 and x.shape == (64000, 7) and signature(x) == expected["input_pcm_sha256"]
            np.save(folder / f"input{i}.npy", x)
            receipts[i] = dict(case=i, session=c["session"], crop_start=c["start"], pcm_sha256=signature(x))
        for stage, env in [("patse", ".venv-gpu"), ("phase", ".venv-phasecoder")]:
            subprocess.run(
                [str(ROOT / env / "bin/python"), __file__, stage, tmp],
                check=True,
                env=dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1"),
            )
        asr = WhisperModel(str(ASR), device="cpu", cpu_threads=3, compute_type="int8", local_files_only=True)
        for i, c in cases.items():
            y = np.load(folder / f"streams{i}.npy")
            result = recognize(asr, {"az0": y[0], "az180": y[1]}, c["ref"])
            receipts[i].update(
                patse=result, waveform_sha256=[signature(v) for v in y], phase=read(folder / f"phase{i}.json")
            )
        js(
            dict(
                patse_weight=sha(WEIGHT),
                asr=plan["asr"],
                subset=SUBSET,
                degrees=[0, 180],
                geometry=sha(GEOMETRY),
                plan=sha(pred),
                rows=list(receipts.values()),
            ),
            "05_model_complementarity/shared_inference.json",
        )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(sys.argv[1], Path(sys.argv[2]))
    else:
        main()
