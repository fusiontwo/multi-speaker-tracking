"""Compare the public Community-1 command with original in-memory inference at two microphone formats."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch
from torchaudio.functional import resample
from pyannote.audio import Pipeline
from scipy.io import wavfile

from common.diarization_runner import annotation_segments
from common.file_hash import sha256_file


def check(weights, source, workspace):
    archive = json.loads(Path("data_external/aishell4/receipt.json").read_text())
    item, = [r for r in archive["files"] if r["file"] == "test/wav/" + source.name]
    if sha256_file(source) != item["sha256"]:
        raise ValueError("Input differs from publisher capture")
    with sf.SoundFile(source) as stream:
        if stream.channels != 8 or stream.samplerate != 16000:
            raise ValueError("Expected original eight-channel input")
        stream.seek(60 * 16000)
        block = stream.read(45 * 16000, always_2d=True, dtype="float32")
    stereo = resample(torch.from_numpy(block[:, :2].T.copy()), 16000, 24000).numpy().T
    inputs = []
    for label, rate, wave in (("eight_16k", 16000, block), ("two_24k", 24000, stereo)):
        path = workspace / (label + ".wav")
        # A fixed IEEE float header keeps the test input reproducible across wall-clock times.
        wavfile.write(path, rate, wave)
        restored, restored_rate = sf.read(path, dtype="float32", always_2d=True)
        if restored_rate != rate or not np.array_equal(restored, wave):
            raise ValueError(f"Changed physical input samples in {label}")
        inputs.append(path)
    out = workspace / "cli"
    subprocess.run([sys.executable, "-m", "baselines.pyannote_community1.run", "--device", "cpu",
                    "--write-rttm", str(weights), str(out), *map(str, inputs)], check=True)
    official = Pipeline.from_pretrained(str(weights)).to(torch.device("cpu"))
    comparisons = {}
    for path in inputs:
        wave, rate = sf.read(path, dtype="float32", always_2d=True)
        with torch.inference_mode():
            pred = official({"waveform": torch.tensor(wave.T.copy()), "sample_rate": rate})
        native = annotation_segments(pred.speaker_diarization)
        actual = json.loads((out / (path.stem + ".json")).read_text())["segments"]
        if not native or native != actual:
            raise ValueError(f"Native and CLI segments differ for {path.stem}")
        comparisons[path.stem] = dict(rate=rate, channels=wave.shape[1], samples=wave.shape[0],
            waveform_sha256=sha256_file(path), float32le_pcm_sha256=hashlib.sha256(wave.astype("<f4",copy=False).tobytes()).hexdigest(),
            segment_count=len(actual), segments=actual)
    return dict(source_sha256=item["sha256"], start_sample=60*16000, source_samples=45*16000,
                pipeline_files={str(p.relative_to(weights)):sha256_file(p) for p in sorted(weights.rglob("*"))
                                if p.is_file() and p.suffix in {".yaml",".bin",".npz"}}, comparisons=comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7)
    np.random.seed(7)
    with tempfile.TemporaryDirectory() as tmp:
        result = check(a.weights, a.source, Path(tmp))
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print({k:v["segment_count"] for k,v in result["comparisons"].items()})
