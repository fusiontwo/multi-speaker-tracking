"""Secondary controls. No local ID tracking, smoothing, VAD gates or manual cache resets."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
import numpy as np
import torch
from scipy.io import wavfile
from transformers import AutoModelForAudioFrameClassification, AutoProcessor
from encoder.spatial_encoder import SpatialEncoder
from encoder.isolated import NemotronTaps
from preprocess.input_data import (
    DEFAULT_MEETINGS,
    geometry,
    prepare_audio,
    STEP,
    HISTORY,
)
from preprocess.features import frontend
from tools.trace_io import Trace
from tools.paths import DIARIZATION_DIR, ROOT
from types import SimpleNamespace

DEST = ROOT / "logs/three_models/controls"


@torch.inference_mode()
def run(name, model, fe, prepared=None, output=None):
    started = time.monotonic()
    trace = Trace()
    path, xyz = prepared or (prepare_audio(name), geometry(name))
    sr, x = wavfile.read(path, mmap=True)
    assert sr == 16000 and x.dtype == np.int16
    n = len(x) // STEP
    print(name, n, x.shape, flush=True)
    spatial = SpatialEncoder(xyz, "cuda")
    original = spatial.positions
    aligned = spatial.mic_embedding.repeat(1, 33, 1)
    taps = NemotronTaps(model)
    batches = []
    layer15 = []
    final = []
    slots = []
    for lo in range(0, n, 48):
        hi = min(lo + 48, n)
        y = (
            torch.tensor(
                x[max(0, lo * STEP - HISTORY) : hi * STEP], device="cuda"
            ).T.float()
            / 32768
        )
        if lo == 0:
            y = torch.nn.functional.pad(y, (HISTORY, 0))
        waves = y[:, HISTORY - 160 :].unfold(1, 4000, STEP).transpose(0, 1).contiguous()
        spatial.positions = aligned
        # Use identical FFT shapes to the online path: batch FFT phase at
        # low-energy bins can differ from single-window execution.
        fixed = torch.cat([spatial.encode_wave(w, trace) for w in waves.split(1)])
        spatial.positions = original
        if not lo:
            first = spatial.encode_wave(waves[:1], trace).cpu().numpy()
        batches.append(fixed.cpu())
        features = []
        for i in range(hi - lo):
            p = i * STEP
            c = SimpleNamespace(
                past=y[:1, p : p + HISTORY], x=y[:1, p + HISTORY : p + HISTORY + STEP]
            )
            features.append(frontend(c, 0, fe, trace))
        layer15.append(taps.acoustic(torch.cat(features)).cpu())
        for feat in features:
            vector, probabilities = taps.context(feat)
            final.append(vector)
            slots.append(probabilities)
        if lo % 960 == 0:
            print(name, hi, round(time.monotonic() - started, 2), flush=True)
    np.savez_compressed(
        output or DEST / f"{name}.npz",
        original_first=first,
        aligned=torch.cat(batches).numpy(),
        acoustic=torch.cat(layer15).numpy(),
        context=torch.stack(final).cpu().numpy(),
        scores=torch.stack(slots).cpu().numpy(),
    )
    print("complete", name, round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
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
    fe.analysis_window = torch.hann_window(fe.win_length, periodic=False, device="cuda")
    print(model.config.streaming_config, flush=True)
    for d in sys.argv[1:] or ("locata", "notsofar", "libricss", "ami", "mtsd", "wolf"):
        for s in DEFAULT_MEETINGS[d]:
            run(s, model, fe)
