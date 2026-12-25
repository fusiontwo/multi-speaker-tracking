"""Fresh runs in the public CLI and the same main.run function for local extensions."""

import os
import json
import sys
import tempfile
from pathlib import Path
import subprocess
from datetime import datetime
from scipy.io import wavfile
from tools.paths import ROOT

M = json.loads((ROOT / "study/manifest.json").read_text())
OUT = ROOT / "logs/three_models"
OLD = ROOT / "archive/v2/logs"


def extension(session, corpus):
    import main
    from preprocess import arrays

    x, segments, sources = arrays.source(corpus, session)
    target = OUT / session
    target.mkdir(exist_ok=True, parents=True)
    ref = target / (session + ".rttm")
    ref.write_text(
        "".join(
            f"SPEAKER {session} 1 {a:.7f} {b - a:.7f} <NA> <NA> {who} <NA> <NA>\n"
            for a, b, who in sorted(segments)
            if b > a
        )
    )
    assert (
        ref.read_bytes()
        == (OLD / "review_v2/extension" / session / ref.name).read_bytes()
    )
    (target / "sources.json").write_text(json.dumps(list(map(str, sources))))
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        wav = Path(tmp) / (session + ".wav")
        wavfile.write(wav, 16000, x)
        del x
        main.require_cuda()
        main.run(
            corpus, session, prepared=(wav, arrays.coordinates(corpus)), target=target
        )


def run():
    os.environ["ARRAY8_UNPACED"] = "1"
    os.environ["ARRAY8_SAVE_FEATURES"] = "0"
    OUT.mkdir(parents=True, exist_ok=True)
    selected = sys.argv[1:]
    order = [
        "task6_recording1",
        "OV20_session0",
        "MTG_32110",
        "ES2004a",
        "01_00015_dis",
        "01_00007_pre",
        *M["extension"],
        "wolf_4",
    ]
    assert set(order) == set(M["baseline"]) | set(M["extension"])
    for s in order:
        if selected and s not in selected:
            continue
        if (OUT / s / "run.json").exists() and (OUT / s / "times.npz").exists():
            continue
        if s == "wolf_4":
            raw = (
                Path(os.getenv("WOLF_ROOT", ROOT.parents[1] / "wolf-dataset"))
                / s
                / "audio"
            )
            if not (OLD / "phase_only" / s / "run.json").exists() or not (
                (ROOT / "data/wolf/wolf_4_array.wav").is_file() or raw.exists()
            ):
                print("Skipping WOLF without source or archived control", flush=True)
                continue
        print(datetime.now(), "start", s, flush=True)
        base = s in M["baseline"]
        args = (
            ["main.py", "--data", M["baseline"][s], "--meeting", s]
            if base
            else ["-m", "study.infer", "--one", s]
        )
        with (OUT / (s + "_run.log")).open("w") as f:
            subprocess.run(
                [sys.executable, "-u", *args],
                stdout=subprocess.DEVNULL if base else f,
                stderr=f,
                check=True,
            )
        print(datetime.now(), "finished", s, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        extension(sys.argv[2], M["extension"][sys.argv[2]])
    else:
        run()
