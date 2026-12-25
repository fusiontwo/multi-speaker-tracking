from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor
from tools.paths import DIARIZATION_DIR
from tools.trace_io import Trace
from preprocess.features import frontend
from preprocess.input_data import stream, prepare_audio, geometry
from encoder.isolated import NemotronTaps


def main():
    torch.set_num_threads(2)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        DIARIZATION_DIR, local_files_only=True
    ).eval()
    fe = AutoProcessor.from_pretrained(
        DIARIZATION_DIR, local_files_only=True
    ).feature_extractor
    fe.analysis_window = torch.hann_window(fe.win_length, periodic=False)
    taps = NemotronTaps(model)
    for file in sorted(Path("logs/three_models/controls").glob("*.npz")):
        s = file.stem
        n = 48
        x = np.load(file)
        feats = [
            frontend(c, 0, fe, Trace())
            for c in stream(prepare_audio(s), 0, n, "cpu", len(geometry(s)))
        ]
        taps.reset()
        y = taps.acoustic(torch.cat(feats))
        out = [taps.context(feat) for feat in feats]
        got = dict(
            acoustic=y,
            context=torch.stack([v[0] for v in out]),
            scores=torch.stack([v[1] for v in out]),
        )
        print(s, flush=True)
        for k, t in got.items():
            ref = x[k][:n]
            print(
                k,
                "abs max",
                np.max(abs(ref - t.numpy())),
                "relative norm",
                np.linalg.norm(ref - t.numpy()) / np.linalg.norm(ref),
            )
        assert (
            not model.model.audio_tower.layers[14]._forward_hooks
            and not model.model.audio_tower.layer_norm._forward_hooks
        )


if __name__ == "__main__":
    main()
