"""Replay the equal-length, independent acoustic windows to verify the archived probe."""

from types import SimpleNamespace
import hashlib
import torch
import numpy as np
from scipy.io import wavfile
from transformers import AutoModelForAudioFrameClassification, AutoProcessor
from encoder.isolated import NemotronTaps
from preprocess.input_data import prepare_audio, STEP, HISTORY as LEFT
from preprocess.features import frontend
from tools.trace_io import Trace
from tools.paths import DIARIZATION_DIR
from .data import M, OUT, EXT, HISTORY, arrays, save


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    taps = NemotronTaps(
        AutoModelForAudioFrameClassification.from_pretrained(
            DIARIZATION_DIR, local_files_only=True
        )
        .cuda()
        .eval()
    )
    fe = AutoProcessor.from_pretrained(
        DIARIZATION_DIR, local_files_only=True
    ).feature_extractor
    fe.mel_filters = fe.mel_filters.float().cuda()
    fe.analysis_window = torch.hann_window(fe.win_length, periodic=False, device="cuda")
    rows = []
    for s, c in (M["baseline"] | M["extension"]).items():
        if c == "wolf" or not (OUT / s / "run.json").exists():
            continue
        base = s in M["baseline"]
        src = (
            wavfile.read(prepare_audio(s), mmap=True)[1]
            if base
            else arrays.source(c, s)[0]
        )
        expected = np.load(
            HISTORY / "controls" / (s + ".npz") if base else EXT / s / "controls.npz"
        )["acoustic"]
        n = len(src) // STEP
        batch = []
        for lo in range(0, n, 48):
            hi = min(n, lo + 48)
            y = (
                torch.tensor(
                    src[max(0, lo * STEP - LEFT) : hi * STEP, :1], device="cuda"
                ).T.float()
                / 32768
            )
            if not lo:
                y = torch.nn.functional.pad(y, (LEFT, 0))
            feats = []
            for p in range(0, (hi - lo) * STEP, STEP):
                q = SimpleNamespace(
                    past=y[:, p : p + LEFT], x=y[:, p + LEFT : p + LEFT + STEP]
                )
                feats.append(frontend(q, 0, fe, Trace()))
            batch.append(taps.acoustic(torch.cat(feats)).cpu())
        actual = torch.cat(batch).numpy()
        delta = np.abs(actual - expected).max()
        print(s, n, delta, flush=True)
        assert np.array_equal(actual, expected)
        rows.append(
            dict(
                session=s,
                chunks=n,
                max_absolute_difference=delta,
                sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
            )
        )
        del src
    save("isolated_verification", rows, OUT)


if __name__ == "__main__":
    run()
