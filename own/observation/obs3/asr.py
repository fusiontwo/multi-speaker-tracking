"""Oracle-boundary ASR, with each interval decoded independently on the fixed reference channel."""

import json
import re
from pathlib import Path
from faster_whisper import WhisperModel
import soundfile as sf
from language import RESULTS, records, rows
from manifest import cleaned


def main():
    info = records()
    name = (
        Path.home()
        / ".cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
    )
    model = WhisperModel(str(name), device="cuda", compute_type="float16")
    path = RESULTS / "asr.jsonl"
    done = {(r["uid"], r["lo"], r["hi"]) for r in map(json.loads, path.open())} if path.exists() else set()
    roster = {}
    for m, r in info.items():
        if r["role"] in ("dev", "test"):
            meta = Path(r["channels"][0]).parents[1] / "gt_meeting_metadata.json"
            roster[m] = re.compile(
                r"\b(?:"
                + "|".join(map(re.escape, json.loads(meta.read_text())["ParticipantAliases"]))
                + r")\b",
                re.I,
            )
    with path.open("a", buffering=1) as out:
        for r in rows("enrollment") + rows("oracle_history"):
            m = r["meeting"]
            key = (r["uid"], r["lo"], r["hi"])
            if m not in roster or key in done:
                continue
            wav, _ = sf.read(info[m]["channels"][0], start=r["lo"], stop=r["hi"], dtype="float32")
            seg, _ = model.transcribe(wav, language="en", beam_size=1, condition_on_previous_text=False)
            text = roster[m].sub("[person]", cleaned(" ".join(s.text for s in seg)))
            out.write(json.dumps(dict(uid=key[0], lo=key[1], hi=key[2], text=text)) + "\n")
            done.add(key)


if __name__ == "__main__":
    main()
