"""Compare real 9/10-channel CLI output to the unchanged released SPATEX network."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

from common.file_hash import sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument("receipt", type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.source.resolve()))
    from pact.inference import encode_azimuth, load_model

    checkpoint = a.source/"checkpoints/spatex_variable.pt"
    config = a.source/"configs/spatex_variable.json"
    model = load_model(config, checkpoint)
    rows = {}
    for mics in (9, 10):
        root = a.audio/"seg_2s"/f"matched_{mics}mic"
        mixture = root/"mixture/000000.wav"
        x, rate = sf.read(mixture, dtype="float32", always_2d=True)
        metadata = root/"meta/000000.json"
        meta = json.loads(metadata.read_text())
        xyz = torch.tensor([meta["mic_xyz"]], dtype=torch.float32)
        clue = encode_azimuth([meta["azim_deg"]], model.azim_embedding[0][0].in_features, model.inference_azimuth_alpha)
        with torch.inference_mode():
            ref = model(torch.from_numpy(x.T)[None], azim_vec=clue, mic_mask=torch.ones(1, mics), mic_xyz=xyz)[0].numpy().T
        out = a.audio/f"cli_{mics}.wav"
        pred, fs = sf.read(out, dtype="float32", always_2d=True)
        if (fs, rate, pred.shape) != (8000, 8000, (16000, mics)) or not np.isfinite(pred).all():
            raise ValueError("CLI output duration, layout or samples changed")
        if not np.array_equal(ref, pred):
            raise ValueError(f"{mics}-microphone CLI differs from the native network: {abs(ref-pred).max()}")
        rows[mics] = dict(equal_samples=pred.size, frames=len(pred), output_sha256=sha256_file(out),
                          metadata_sha256=sha256_file(metadata), mixture_sha256=sha256_file(mixture))
    a.receipt.write_text(json.dumps(dict(checkpoint_sha256=sha256_file(checkpoint),
        config_sha256=sha256_file(config), conditions=rows, device="cpu"), indent=2)+"\n")


if __name__ == "__main__":
    main()
