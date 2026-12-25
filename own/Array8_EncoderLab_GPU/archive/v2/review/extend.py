"""Run frozen extension with original main loop, no writes to baseline."""

import contextlib
import gc
import json
import sys
import tempfile
import traceback
import shutil
from pathlib import Path
import main
from preprocess import arrays
from tools import native_probe, native_words
import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor
from tools.paths import DIARIZATION_DIR
from scipy.io import wavfile

OUT = Path("logs/review_v2")


def one(session, corpus, tmp):
    dest = OUT / "extension" / session
    if (dest / "complete").exists():
        return
    work = tmp / session
    work.mkdir()
    x, rows, paths = arrays.source(corpus, session)
    wav = work / (session + ".wav")
    wavfile.write(wav, 16000, x)
    del x
    (work / (session + ".rttm")).write_text(
        "".join(
            f"SPEAKER {session} 1 {a:.7f} {b - a:.7f} <NA> <NA> {who} <NA> <NA>\n"
            for a, b, who in sorted(rows)
            if b > a
        )
    )
    (work / "sources.json").write_text(json.dumps(list(map(str, paths))))
    prepared = (wav, arrays.coordinates(corpus))
    with (
        (work / "gpu.log").open("w", buffering=1) as f,
        contextlib.redirect_stdout(f),
        contextlib.redirect_stderr(f),
    ):
        main.run(corpus, session, prepared=prepared, target=work)
        gc.collect()
        torch.cuda.empty_cache()
        model = (
            AutoModelForAudioFrameClassification.from_pretrained(
                DIARIZATION_DIR, local_files_only=True
            )
            .eval()
            .cuda()
        )
        fe = AutoProcessor.from_pretrained(
            DIARIZATION_DIR, local_files_only=True
        ).feature_extractor
        fe.mel_filters = fe.mel_filters.float().cuda()
        fe.analysis_window = torch.hann_window(
            fe.win_length, periodic=False, device="cuda"
        )
        controls = tmp / "controls"
        controls.mkdir(exist_ok=True)
        native_probe.run(session, model, fe, prepared, controls / (session + ".npz"))
        native_words.RUN = tmp
        native_words.export(work / "run.json")
        (controls / (session + ".npz")).rename(work / "controls.npz")
        from .compact import compact

        compact(work)
        wav.unlink()
        (work / "complete").write_text("main + native\n")
    dest.parent.mkdir(exist_ok=True)
    shutil.copytree(work, dest, dirs_exist_ok=True)
    print("saved", session, flush=True)


if __name__ == "__main__":
    main.REALTIME = False
    main.require_cuda()
    for s, c in json.load(open("review/manifest.json"))["extension"].items():
        if sys.argv[1:] and s not in sys.argv[1:]:
            continue
        print("start", s, flush=True)
        with tempfile.TemporaryDirectory(dir="/dev/shm") as t:
            try:
                one(s, c, Path(t))
            except Exception:
                traceback.print_exc()
