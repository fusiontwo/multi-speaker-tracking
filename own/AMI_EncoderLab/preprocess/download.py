"""AMI Array1 8채널 음성을 프로젝트의 data/<split>/<회의 ID>/audio/에 저장한다."""

import re
import shutil
import time
import urllib.request
import wave
from tools.paths import DATA_DIR
from preprocess.splits import partitions, split_of

SPLIT = "dev"
MEETING = "ES2011a"  # None downloads the entire selected split


def get_meeting(meeting):
    if re.fullmatch("[A-Z]{2}[0-9]{4}[a-z]?", meeting) is None:
        raise ValueError("AMI meeting ID, e.g. ES2002a")
    base = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
    dest = DATA_DIR / split_of(meeting) / meeting / "audio"
    dest.mkdir(exist_ok=True, parents=True)
    lengths = set()
    for ch in range(1, 9):
        name = f"{meeting}.Array1-{ch:02d}.wav"
        f = dest / name
        tmp = dest / (name + ".part")
        for i in range(6):
            try:
                print(name, "attempt", i + 1, flush=True)
                if not f.exists():
                    url = f"{base}/{meeting}/audio/{name}"
                    with (
                        urllib.request.urlopen(url, timeout=120) as src,
                        tmp.open("wb") as out,
                    ):
                        shutil.copyfileobj(src, out)
                with wave.open(str(f if f.exists() else tmp)) as wav:
                    if (
                        wav.getframerate() != 16000
                        or wav.getnchannels() != 1
                        or wav.getsampwidth() != 2
                    ):
                        raise wave.Error("unexpected WAV format")
                    n = wav.getnframes()
                    wav.setpos(n - 1)
                    if len(wav.readframes(1)) != 2:
                        raise EOFError("short file")
                lengths.add(n)
                if not f.exists():
                    tmp.rename(f)
                break
            except (OSError, EOFError, wave.Error):
                if i == 5 or f.exists():
                    raise
                time.sleep(2 + i)
    if len(lengths) != 1:
        raise ValueError("Different lengths. Check source files.")
    print("OK", dest, lengths.pop() / 16000, "seconds")


if __name__ == "__main__":
    group = partitions()[SPLIT]
    if MEETING is not None and MEETING not in group:
        raise ValueError(f"{MEETING} does not belong to {SPLIT}")
    for name in [MEETING] if MEETING else group:
        get_meeting(name)
