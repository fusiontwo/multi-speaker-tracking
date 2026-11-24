"""I/O compatibility for upstream Pyannote 3.1 on installed Torch/torchaudio 2.14/2.11.
No inference weights, segmentation thresholds or clustering logic changed.
"""

import collections
import torch
import torchaudio
import soundfile as sf

if not hasattr(torchaudio, "AudioMetaData"):
    torchaudio.AudioMetaData = collections.namedtuple(
        "AudioMetaData", "sample_rate num_frames num_channels bits_per_sample encoding"
    )


def info(path, **kwargs):
    s = sf.info(path)
    return torchaudio.AudioMetaData(s.samplerate, s.frames, s.channels, 16, "PCM_S")


def load(
    path, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, **kwargs
):
    x, sr = sf.read(
        path, start=frame_offset, frames=num_frames, dtype="float32", always_2d=True
    )
    return torch.from_numpy(x.T.copy() if channels_first else x.copy()), sr


torchaudio.info = info
torchaudio.load = load
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]
