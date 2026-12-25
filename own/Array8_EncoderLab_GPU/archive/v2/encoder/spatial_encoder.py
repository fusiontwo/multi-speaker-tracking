# Copyright 2026 Google LLC. Apache-2.0, see licenses/LICENSE-Apache-2.0.txt.
# PyTorch inference port of PhaseCoder @ 7db2e47. See spatial_jax.py for the
# reference. Preserve the original patch order, mic repeats, heads and weights.
"""All audio-dependent PhaseCoder operations run on the selected torch device."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import get_window
from torch import nn

from tools.paths import SPATIAL_WEIGHTS
from tools.prepare_weights import verify
from tools.trace_io import Trace

from .mic_geometry import arbitrary_mic_geometry_embeddings


class SpatialEncoder(nn.Module):
    def __init__(self, xyz, device):
        super().__init__()
        verify(
            SPATIAL_WEIGHTS,
            "b2db14d81d5fb495b8d9d1a120d892e32a89d8f11d35f0c32e3270ca7b59236f",
        )
        with np.load(SPATIAL_WEIGHTS, allow_pickle=False) as data:
            if len(data.files) != 95:
                raise ValueError("Incomplete PhaseCoder weights")
            for key in data.files:
                self.register_buffer(
                    key.removesuffix(".value").replace(".", "__"),
                    torch.from_numpy(data[key]),
                )
        self.register_buffer("xyz", torch.as_tensor(xyz, dtype=torch.float32))
        mic = torch.as_tensor(
            arbitrary_mic_geometry_embeddings(xyz), dtype=torch.float32
        )[None]
        self.register_buffer("mic_embedding", mic)
        self.register_buffer("positions", mic.repeat_interleave(33, dim=1))
        indices = torch.cat(
            (
                torch.zeros(1, dtype=torch.long),
                torch.arange(1, 34).repeat_interleave(len(xyz)),
            )
        )
        self.register_buffer(
            "frame_pe", self.w("sin_embedding_layer_frames.pe")[:, indices]
        )
        self.register_buffer(
            "window", torch.from_numpy(get_window("hann", 256).astype("float32"))
        )
        self.to(device).eval()

    def w(self, key):
        return getattr(self, key.replace(".", "__"))

    def dense(self, x, key):
        return x @ self.w(key + ".kernel") + self.w(key + ".bias")

    def norm(self, x, key):
        return F.layer_norm(
            x, (256,), self.w(key + ".scale"), self.w(key + ".bias"), 1e-6
        )

    def block(self, x, i, trace):
        base = f"transformer_block_list.{i}."
        tag = f"spatial.block{i + 1:02d}"

        def op(k, a, b):
            return trace(tag + "." + k, a, b, "B,L,D", op=True)

        qkv = []
        for kind in ("query", "key", "value"):
            key = base + "attention." + kind
            # Q,K,V are four heads of width 256, not four heads of width 64.
            v = (x @ self.w(key + ".kernel").flatten(1)).unflatten(
                -1, (4, 256)
            ) + self.w(key + ".bias")
            qkv.append(op(kind, x, v).transpose(1, 2))
        context = (
            F.scaled_dot_product_attention(*qkv, dropout_p=0.0)
            .transpose(1, 2)
            .flatten(2)
        )
        att = op(
            "attention",
            x,
            context @ self.w(base + "attention.out.kernel").flatten(0, 1)
            + self.w(base + "attention.out.bias"),
        )
        mix = op("residual1", x, x + att)
        h = op("norm1", mix, self.norm(mix, base + "layer_norm_1"))
        f = op("fc1", h, self.dense(h, base + "dense_1"))
        f = op("relu", f, f.relu())
        f = op("fc2", f, self.dense(f, base + "dense_2"))
        mix = op("residual2", h, h + f)
        y = op("norm2", mix, self.norm(mix, base + "layer_norm_2"))
        return trace(tag, x, y)

    @torch.inference_mode()
    def step(self, chunk, trace=None):
        trace = trace or Trace()
        wave = torch.cat([chunk.past[:, -160:], chunk.x], 1)[None]
        trace("spatial.wave", chunk.x, wave.transpose(1, 2))
        return self.encode_wave(wave, trace)

    @torch.inference_mode()
    def encode_wave(self, wave, trace):
        """Evaluate independent 250 ms patches in a batch."""
        # Match jax.scipy.signal.stft with zero boundaries and a padded last frame.
        frames = F.pad(wave, (128, 128 + (-wave.shape[-1]) % 128)).unfold(-1, 256, 128)
        bins = (torch.fft.rfft(frames * self.window) / 128).transpose(2, 3)
        trace("spatial.stft", wave, bins)
        mag = trace("spatial.magnitude", bins, bins.abs())
        phase = trace("spatial.phase_rad", bins, bins.angle())
        packed = torch.cat((mag.transpose(1, 3), phase.transpose(1, 3)), dim=-1)
        trace("spatial.mag_phase", bins, packed)
        patches = (
            torch.cat(packed.chunk(2, dim=-1), dim=2).transpose(2, 3).flatten(1, 2)
        )
        trace("spatial.patches", packed, patches)
        x = trace("spatial.projection", patches, self.dense(patches, "proj_layer"))
        x = trace(
            "spatial.prepend_cls",
            x,
            torch.cat((self.cls_tokens.expand(len(wave), -1, -1), x), dim=1),
        )
        trace("spatial.xyz", self.xyz, self.mic_embedding)
        trace("spatial.repeat_mic", self.mic_embedding, self.positions, op=True)
        x = trace(
            "spatial.add_mic",
            x,
            torch.cat((x[:, :1], x[:, 1:] + self.positions), dim=1),
        )
        x = trace("spatial.add_frame", x, x + self.frame_pe)
        x = trace(
            "spatial.add_sequence", x, x + self.w("sin_embeddings.pe")[:, : x.shape[1]]
        )
        for i in range(5):
            x = self.block(x, i, trace)
        h = trace("spatial.cls", x, x[:, 0])
        for i in [1, 2]:
            y = trace(f"spatial.dense{i}", h, self.dense(h, f"dense_{i}"))
            h = trace(f"spatial.relu{i}", y, y.relu())
        for name, key in [
            ("azimuth", "dense_azimuth"),
            ("distance", "dense_dist"),
            ("elevation", "dense_elevation"),
        ]:
            score = trace("spatial." + name + ".logits", h, self.dense(h, key))
            trace("spatial." + name, score, score.softmax(-1))
        return trace("spatial.embedding", x[:, 0], h)
