"""Compute small illustration samples from the actual 6.72–6.96 s LibriCSS chunk."""

from pathlib import Path
import numpy as np
import torch
from transformers import AutoProcessor
from preprocess.features import frontend
from preprocess.input_data import stream, geometry
from encoder.spatial_encoder import SpatialEncoder
from tools.paths import ROOT, ASR_DIR
from tools.trace_io import Trace


@torch.inference_mode()
def main():
    name = "OV20_session0"
    torch.set_num_threads(1)
    audio = ROOT / f"data/libricss/{name}_array.wav"
    frame = list(stream(audio, 0, 29, "cpu", 7))[-1]
    fe = AutoProcessor.from_pretrained(ASR_DIR, local_files_only=True).feature_extractor
    fe.analysis_window = torch.hann_window(fe.win_length, periodic=False)
    mel = frontend(frame, 0, fe, Trace())[0].numpy().T
    maps = {}

    def tap(layer, x, y, *args, **kwargs):
        if layer in ["spatial.magnitude", "spatial.phase_rad"]:
            maps[layer.split(".")[1]] = y[0, :3].numpy()
        return y

    SpatialEncoder(geometry(name), "cpu").step(frame, tap)
    m = frame.x[0].numpy().reshape(96, -1)
    wave = np.stack((m.min(1), m.max(1)))
    wave /= abs(wave).max()
    np.savez_compressed(
        Path(__file__).with_name("architecture_example.npz"),
        wave=wave.astype("f2"),
        mel=mel.reshape(32, 4, 24).mean(1).astype("f2"),
        magnitude=np.log10(
            maps["magnitude"][:, :128].reshape(3, 32, 4, 33).mean(2) + 1e-8
        ).astype("f2"),
        phase=maps["phase_rad"][0, 1::4, :].astype("f2"),
    )


if __name__ == "__main__":
    main()
