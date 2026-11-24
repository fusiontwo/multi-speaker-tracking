"""Within-backbone array and generated-text-history interventions on NOTSOFAR dev."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import numpy as np
import soundfile as sf

from baselines.moss_transcribe_diarize.run import DEFAULT_PROMPT, ROOT, Transcriber

SR = 16000
WINDOW = 30


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def beam_channels(prefix, target):
    # Broadband GCC-PHAT estimated on past audio. Limit to +/- 8 samples.
    # Zero-pad the non-overlapping edge rather than wrapping audio in time.
    spec = np.fft.rfft(prefix, axis=0)
    cross = spec * spec[:, :1].conj()
    corr = np.fft.irfft(cross / np.maximum(abs(cross), 1e-10), n=len(prefix), axis=0)
    lags = np.arange(-8, 9)
    shifts = lags[np.argmax(corr[lags], axis=0)]
    aligned = np.zeros_like(target)
    for c, shift in enumerate(shifts):
        if shift > 0:
            aligned[:-shift, c] = target[shift:, c]
        elif shift < 0:
            aligned[-shift:, c] = target[:shift, c]
        else:
            aligned[:, c] = target[:, c]
    return np.mean(aligned, axis=1), shifts.tolist()


def with_history(text):
    return (
        DEFAULT_PROMPT
        + "\n以下为前一段音频的转写，仅作为上下文，不要重复。只转写当前音频。\n"
        + text
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/moss_transcribe_diarize"
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = Transcriber(args.weights)
    sessions = [json.loads(line) for line in args.manifest.open()]
    sessions = sorted(
        (r for r in sessions if r["dataset"] == "notsofar" and r["split"] == "dev"),
        key=lambda r: r["session"],
    )[: args.limit]
    with tempfile.TemporaryDirectory() as tmp:
        clips = Path(tmp)
        histories = {}
        provenance = {}
        for s in sessions:
            r = next(r for r in s["recordings"] if r["recording"] == "mc_plaza_0")
            buf = []
            for p in r["audio_paths"]:
                x, rate = sf.read(p, start=30 * SR, frames=60 * SR, dtype="float32")
                if rate != SR or x.shape != (60 * SR,):
                    raise ValueError(p)
                buf.append(x)
            past, current = np.split(np.stack(buf, axis=1), 2)
            sid = s["session"]
            t0 = time.perf_counter()
            beam, shifts = beam_channels(past, current)
            frontend_seconds = time.perf_counter() - t0
            paths = {}
            for label, audio in [
                ("history", past[:, 0]),
                ("mono", current[:, 0]),
                ("array", beam),
            ]:
                path = clips / f"{sid}.{label}.wav"
                sf.write(path, audio, SR, subtype="FLOAT")
                paths[label] = digest(path)
            provenance[sid] = dict(
                channels=r["audio_paths"],
                shifts_samples=shifts,
                waveform_sha256=paths,
                frontend_seconds=frontend_seconds,
                prefix=[30, 60],
                target=[60, 90],
            )
            histories[sid] = model.transcribe(clips / f"{sid}.history.wav", limit=512)
            print("history", sid, flush=True)
        ids = list(histories)
        for i, sid in enumerate(ids):
            # Same current waveform and default instruction. Unrelated history rotates one session.
            conditions = {}
            for kind in ("mono", "array"):
                for level in ("none", "correct", "unrelated"):
                    source = ids[(i + 1) % len(ids)] if level == "unrelated" else sid
                    prompt = (
                        DEFAULT_PROMPT
                        if level == "none"
                        else with_history(histories[source]["text"])
                    )
                    conditions[f"{kind}_{level}"] = model.transcribe(
                        clips / f"{sid}.{kind}.wav", prompt, limit=512
                    )
            (args.out / (sid + ".json")).write_text(
                json.dumps(
                    dict(
                        session=sid,
                        **provenance[sid],
                        history=histories[sid],
                        unrelated_history_session=ids[(i + 1) % len(ids)],
                        conditions=conditions,
                    ),
                    ensure_ascii=False,
                )
            )
            print("scored", sid, flush=True)


if __name__ == "__main__":
    main()
