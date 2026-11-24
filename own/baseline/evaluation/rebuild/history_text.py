"""Replay one microphone with equally long preceding plain-text or unrelated histories."""

import argparse
import json
from pathlib import Path
import re
import tempfile
import soundfile as sf
from baselines.moss_transcribe_diarize.run import DEFAULT_PROMPT, ROOT, Transcriber


def plain_words(text):
    return re.sub(r"\[(?:-?[\d.]+|S\d+)\]", " ", text).split()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("paired_run", "cohort", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/moss_transcribe_diarize"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    model = Transcriber(a.weights)
    rows = {
        p.stem: json.loads(p.read_text()) for p in sorted(a.paired_run.glob("*.json"))
    }
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "current.wav"
        for sid, row in rows.items():
            x, rate = sf.read(
                a.cohort / (sid + ".wav"), start=960000, frames=480000, dtype="float32"
            )
            assert rate == 16000 and len(x) == 480000
            sf.write(target, x, rate, subtype="FLOAT")
            mine = plain_words(row["history"]["text"])
            other = plain_words(
                rows[row["unrelated_history_session"]]["history"]["text"]
            )
            n = min(32, len(mine), len(other))
            conditions = {}
            for label, hist in [("empty", []), ("same", mine), ("unrelated", other)]:
                history = " ".join(hist[-n:]) if n else ""
                prompt = (
                    DEFAULT_PROMPT
                    + "\n前一段的对话文字仅供参考。本段时间从0秒开始。仅转写当前音频。\n"
                    + history
                )
                conditions[label] = model.transcribe(target, prompt, limit=512)
            (a.out / (sid + ".json")).write_text(
                json.dumps(
                    dict(
                        session=sid,
                        history_words=n,
                        unrelated=row["unrelated_history_session"],
                        conditions=conditions,
                    ),
                    ensure_ascii=False,
                )
            )
            print(sid, n, flush=True)


if __name__ == "__main__":
    main()
