"""Run the unmodified MCA inference path and two equal-current-input covariance/context checks."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from context import PRE, FS, load
from model_pairs import crop_mc, load_models, native_nsd


class BackgroundContext:
    def __init__(self, frames, block, clip, reverse):
        self.frames = frames
        self.offset = block * FS
        self.clip = clip
        self.reverse = reverse

    def __len__(self):
        return self.frames

    def seek(self, at):
        self.at = at

    def read(self, size, dtype):
        time = np.arange(self.at, self.at + size) - self.offset
        indexes = np.mod(time, FS)
        if self.reverse:
            indexes = np.where((time >= 0) & (time < FS), indexes, FS - 1 - indexes)
        return self.clip[indexes].astype(dtype)


if __name__ == "__main__":
    torch.set_num_threads(2)
    _, model, nsd, bank, stft = load_models()
    records = load(PRE / "recordings.json")
    manifest = pd.read_csv(sys.argv[1])
    for sid, part in manifest.groupby("session"):
        row = records[sid]
        a, _, _, _ = native_nsd.infer(Path(row["native_front"]), nsd, bank)
        p = a["probabilities"]
        blocks = part.block.to_numpy()
        with sf.SoundFile(row["raw"][0]) as source:
            orig, ids, _, _ = crop_mc(source, blocks, p, model, stft)
            for j, (i, r) in enumerate(part.iterrows()):
                source.seek(r.block * FS)
                x = source.read(FS, dtype="float32")
                packet = dict(original=orig[j].T, original_ids=ids[j])
                for rev, key in [(False, "repeated"), (True, "reversed")]:
                    handle = BackgroundContext(len(source), r.block, x, rev)
                    wave, slots, _, _ = crop_mc(handle, np.array([r.block]), p, model, stft)
                    packet[key] = wave[0].T
                    packet[key + "_ids"] = slots[0]
                np.savez(Path(sys.argv[2]) / f"{i}.npz", **packet)
