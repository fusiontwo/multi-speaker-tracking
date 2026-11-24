"""Change only DiCoW's speaker-activity cue on the same 30 s of a real meeting."""

import argparse
import json
from pathlib import Path
import soundfile as sf
from baselines.dicow.run import Transcriber


def crop(rows, shift):
    return [
        dict(
            speaker=r["speaker"],
            start=max(0, r["start"] + shift - 60),
            end=min(30, r["end"] + shift - 60),
        )
        for r in rows
        if r["end"] + shift > 60 and r["start"] + shift < 90
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "cohort", "predictions", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--limit", type=int, default=12)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    model = Transcriber(a.weights)
    for path in sorted(a.cohort.glob("*.json"))[: a.limit]:
        reference = json.loads(path.read_text())["reference"]
        predicted = json.loads((a.predictions / path.name).read_text())["segments"]
        audio, rate = sf.read(
            path.with_suffix(".wav"),
            start=60 * 16000,
            frames=30 * 16000,
            dtype="float32",
        )
        assert rate == 16000 and audio.shape == (30 * rate,)
        rows = {}
        for label, segs in (
            ("oracle", crop(reference, 0)),
            ("estimated", crop(predicted, 0)),
            ("delayed_1s", crop(predicted, 1)),
        ):
            rows[label] = model.decode(audio, segs)
        (a.output / path.name).write_text(
            json.dumps(
                dict(
                    input_start=60,
                    input_end=90,
                    upstream=a.predictions.name,
                    conditions=rows,
                )
            )
        )
        print(path.stem, flush=True)


if __name__ == "__main__":
    main()
