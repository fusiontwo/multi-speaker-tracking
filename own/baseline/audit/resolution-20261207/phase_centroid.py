"""Replay a real development utterance through a direct-arrival array with a central microphone."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "recipes"), str(ROOT / ".artifacts/src/phasecoder-pristine-7db2e47c")]
import phasecoder_1p5m_retrain_20261202 as training
from phasecoder_jax import phasecoder_model as official


def main():
    xyz = np.array([[0,0,0], [2,0,0], [-2,0,0], [0,2,0], [0,-2,0], [0,0,2], [1,0,-1], [-1,0,-1]]) / 32.
    assert np.all(xyz.mean(axis=0) == 0)
    with np.errstate(invalid="ignore"):
        original = official.arbitrary_mic_geometry_embeddings(xyz)
    fixed = training.mpe_batch(xyz[None])[0]
    assert not np.isfinite(original[0]).all() and not fixed[0].any()
    np.testing.assert_allclose(fixed[1:], original[1:], atol=1e-12, rtol=0)
    worst = training.check_mpe(official)
    source = next(iter(sorted((ROOT / ".artifacts/data/librispeech-spatex-train/LibriSpeech/dev-clean").rglob("*.flac"))))
    mono, fs = sf.read(source, frames=32000)
    assert len(mono)==32000 and fs==16000
    direction = np.array([2.,-1.,.5])
    distance = np.linalg.norm(direction-xyz, axis=1)
    # Same finite-distance free-field source, causal arrival and inverse-distance gain.
    samples = np.arange(len(mono))
    waves = np.stack([np.interp(samples-fs*d/343., samples, mono, left=0, right=0)/d for d in distance], axis=1)
    with tempfile.TemporaryDirectory() as stage:
        d = Path(stage)
        sf.write(d/"scene.wav",waves,fs,subtype="PCM_24")
        (d/"geometry.json").write_text(json.dumps(dict(mic_xyz=xyz.tolist())))
        cmd=["python3","-B","-m","research_baseline.inference","phasecoder",str(d/"scene.wav"),str(d/"az.csv"),
             "--geometry",str(d/"geometry.json"),"--gain","raw"]
        subprocess.run(cmd,cwd=ROOT,check=True,stdout=sys.stderr)
        with (d/"az.csv").open() as stream:
            rows=list(csv.DictReader(stream))
        assert len(rows)==8 and all(0 <= int(r["class"]) < 38 for r in rows)
        print(json.dumps(dict(utterance=source.stem, sample_rate=fs, mic_xyz=xyz.tolist(), source_xyz=direction.tolist(),
            delays_samples=(fs*distance/343.).tolist(), original_nonfinite=int((~np.isfinite(original)).sum()),
            corrected_nonfinite=int((~np.isfinite(fixed)).sum()), random_geometry_max_abs_error=worst,
            pcm_wav_sha256=hashlib.sha256((d/"scene.wav").read_bytes()).hexdigest(), cli_output=rows),indent=2))


if __name__ == "__main__":
    main()
