"""English target-speaker transcription with the local Dixtral_QA release."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys


BASE = Path(__file__).resolve().parents[2]
ART = BASE / ".artifacts"


def _read_turns(raw, recording, audio_seconds):
    turns = []
    for line, text in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not text.strip() or text.lstrip().startswith("#"):
            continue
        fields = text.split()
        if len(fields) < 8 or fields[:3] != ["SPEAKER", recording, "1"]:
            raise ValueError(f"RTTM line {line} must describe {recording!r} on channel 1")
        start, duration = map(float, fields[3:5])
        end = start + duration
        # RTTM writers commonly round to milliseconds.
        if not (math.isfinite(end) and 0 <= start < audio_seconds and duration > 0
                and end <= audio_seconds + 0.0005):
            raise ValueError(f"RTTM interval on line {line} is outside the recording or invalid")
        turns.append(dict(start=start, end=min(end, audio_seconds), speaker=fields[7]))
    return sorted(turns, key=lambda turn: turn["start"])


def _transcribe(samples, turns, checkpoint):
    import torch

    root = (ART / "src/dixtral").resolve(strict=True)
    # The pinned HF modeling module imports src.models from the official checkout.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("dixtral_recording_demo", root / "demo/pipeline.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    demo.DIXTRAL_MODEL = str(checkpoint)

    class ActivityConditionedDemo(demo.DixtralDemoProcessor):
        def __init__(self):
            self.device = torch.device("cpu")
            self._load_model()
            self.model.to(self.device)

    decoder = ActivityConditionedDemo()
    speakers = demo.speakers_by_arrival(turns)
    texts = decoder.transcribe_speakers(samples, turns, speakers)
    return speakers, dict(zip(speakers, texts, strict=True))


def run(audio_path, activity_rttm, *, conditioning):
    """Return JSON-ready, whole-recording transcripts keyed by supplied RTTM speaker.

    audio_path is a mono 16 kHz WAV. Its stem must match the RTTM file ID.
    conditioning is the caller's explicit 'oracle' or 'estimated' provenance.
    """
    import numpy as np
    import soundfile as sf

    if conditioning not in ("oracle", "estimated"):
        raise ValueError("conditioning must be 'oracle' or 'estimated'")
    audio = Path(audio_path)
    raw = Path(activity_rttm).read_bytes()
    pin = json.loads((BASE / "locks/hub.json").read_bytes())["dixtral"]
    with sf.SoundFile(audio) as stream:
        if (stream.format not in ("WAV", "WAVEX", "RF64") or stream.channels != 1
                or stream.samplerate != 16000 or not len(stream)):
            raise ValueError("Dixtral requires a nonempty mono 16 kHz WAV")
        seconds = len(stream) / stream.samplerate
        turns = _read_turns(raw, audio.stem, seconds)
        speakers, per_speaker = [], {}
        if turns:
            samples = stream.read(dtype="float32")
            if not np.isfinite(samples).all():
                raise ValueError("WAV contains non-finite samples")
            snapshot = ART / "hub" / ("models--" + pin["id"].replace("/", "--")) / "snapshots" / pin["revision"]
            speakers, per_speaker = _transcribe(samples, turns, snapshot.resolve(strict=True))
    return dict(model=pin["id"], revision=pin["revision"], recording=audio.stem,
                conditioning=conditioning, activity_sha256=hashlib.sha256(raw).hexdigest(),
                audio_seconds=seconds, speakers=speakers, per_speaker=per_speaker)
