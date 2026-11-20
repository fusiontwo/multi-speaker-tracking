"""Frozen evaluation conventions shared by the raw-recovery experiment."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from export_ground_truth import normalize

RUN = ROOT / "recordings/20261111_205142_006869_conference_16ch"
OUT = ROOT / "experiments/raw_recovery_v1"
PRIOR = ROOT.parent / "motivation_exp"
MODEL = PRIOR / "data/models/whisper-large-v3-turbo"
SR = 16000
DECODE = dict(language="en", beam_size=5, temperature=0., vad_filter=False,
              word_timestamps=True, condition_on_previous_text=False)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def refs():
    return [json.loads(line) for line in (RUN / "ground_truth/utterances_recording_estimated.jsonl").read_text().splitlines()]


def plan():
    return read(RUN / "session.json")


def raw_path():
    return Path(read(RUN / "completion_summary.json")["raw"])


def audio(path, start=0., end=None):
    with sf.SoundFile(path) as w:
        sr = w.samplerate
        first = max(0, round(start*sr))
        last = len(w) if end is None else min(len(w), round(end*sr))
        w.seek(first)
        x = w.read(max(0, last-first), dtype="float32", always_2d=True)
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR)
        x = resample_poly(x, SR//g, sr//g, axis=0).astype(np.float32)
    return x


def reference_audio(row):
    session = Path(read(RUN / "run.json")["playback_session"])
    return audio(session/f"speaker_{row['output_speaker_number']:02d}.wav", row["playback_start"], row["playback_end"])[:, 0]


def score(reference, hypothesis):
    import jiwer
    r, h = normalize(reference), normalize(hypothesis)
    a = jiwer.process_words(r, h)
    n = len(r.split())
    errors = a.substitutions+a.deletions+a.insertions
    return dict(reference=r, hypothesis=h, n_words=n, errors=errors, substitutions=a.substitutions,
                deletions=a.deletions, insertions=a.insertions, hits=a.hits,
                wer=errors/max(n, 1), deletion_rate=a.deletions/max(n, 1),
                empty=not bool(h), success=bool(n and errors/n <= .20))


def asr_input(x):
    """One scalar AFTER channel selection/beamforming, never per-channel spatial normalization."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite ASR signal")
    rms = float(np.sqrt(np.mean(x.astype(np.float64)**2))) if len(x) else 0.
    peak = float(np.max(np.abs(x))) if len(x) else 0.
    gain = min(10**(-23/20)/max(rms, 1e-12), .95/max(peak, 1e-12)) if rms > 1e-10 else 1.
    return np.ascontiguousarray(x*gain), dict(gain=gain, input_rms=rms, input_peak=peak,
                                            rule="mono RMS -23 dBFS with peak <=0.95; one scalar after spatial processing")


class ASR:
    def __init__(self):
        import torch
        from faster_whisper import WhisperModel
        torch.set_num_threads(4)
        torch.manual_seed(20261111)
        t = time.perf_counter()
        self.model = WhisperModel(str(MODEL), device="cuda", compute_type="float16", cpu_threads=4)
        self.load_seconds = time.perf_counter()-t
        self.vad_model = None

    def transcribe(self, x):
        t = time.perf_counter()
        y, level = asr_input(x)
        segs, info = self.model.transcribe(y, **DECODE)
        segs = list(segs)
        words = [dict(start=float(w.start), end=float(w.end), word=w.word.strip(), probability=float(w.probability))
                 for s in segs for w in (s.words or [])]
        return dict(text=" ".join(s.text.strip() for s in segs), words=words,
                    seconds=time.perf_counter()-t, level=level,
                    segments=[dict(start=s.start, end=s.end, text=s.text, avg_logprob=s.avg_logprob,
                                   no_speech_prob=s.no_speech_prob) for s in segs])

    def vad(self, x):
        import torch
        from silero_vad import load_silero_vad, get_speech_timestamps
        if self.vad_model is None:
            self.vad_model = load_silero_vad()
        y, _ = asr_input(x)
        t = time.perf_counter()
        events = get_speech_timestamps(torch.from_numpy(y), self.vad_model, sampling_rate=SR, return_seconds=True)
        return events, time.perf_counter()-t


def record_result(path, result):
    dump(path, result)


def signature():
    return dict(model=str(MODEL), decode=DECODE, normalization="export_ground_truth.normalize",
                precision="float16", asr_level="RMS -23 dBFS capped at peak 0.95, per mono input",
                model_load_not_in_action_time=True, sample_rate=SR)
