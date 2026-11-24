import os

os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
import soundfile as sf
import torch
from pyannote.audio import Pipeline
from common.diarization_runner import annotation_segments, run


def load(args):
    pipeline = Pipeline.from_pretrained(str(args.weights)).to(torch.device(args.device))

    def predict(path):
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        result = pipeline(
            {"waveform": torch.from_numpy(audio.T), "sample_rate": rate}
        )
        return annotation_segments(result.speaker_diarization)

    return predict


if __name__ == "__main__":
    run(load, require_mono_16k=False)
