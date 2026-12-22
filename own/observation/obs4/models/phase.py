"""Frozen torch inference port of PhaseCoder v1 (Google DeepMind, Apache-2.0).
See reports/phasecoder.md for provenance, compatibility and tests.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def geometry(xyz):
    """MPE. Define the continuous extension at the centroid as zero."""
    x = xyz.double() - xyz.double().mean(-2, keepdim=True)
    r = x.norm(dim=-1, keepdim=True)
    theta = torch.acos((x[..., 2:] / r.clamp_min(1e-20)).clamp(-1, 1))
    phi = torch.atan2(x[..., 1:2], x[..., :1])
    v = torch.arange(64, device=x.device, dtype=x.dtype) * (torch.pi / 8)
    return (7 * r * torch.cat([f(v + a) for a in (theta, phi)
                               for f in (torch.cos, torch.sin)], dim=-1)).float()


def patches(wav):
    """Reproduce utils.get_mag_phase_features and concatenate per microphone."""
    x = wav.float().transpose(1, 2)
    n = x.size(-1)
    x = F.pad(x, (128, 128 + (-n) % 128))
    win = torch.hann_window(256, device=x.device)
    stft = torch.fft.rfft(x.unfold(2, 256, 128) * win) / 128.
    return torch.cat([stft.abs(), stft.angle()], -1).transpose(1, 2)


class PhaseCoder(torch.nn.Module):
    """Input shapes [batch, samples at 16kHz, mics], [batch, mics, xyz in meters].
    xyz may omit the batch axis. Apply to bounded chunks only (default 4000 samples).
    """
    def __init__(self, path=Path(__file__).with_name("phaseweights.npz")):
        super().__init__()
        with np.load(path) as state:
            for name, arr in state.items():
                self.register_buffer(name.replace(".", "_"), torch.from_numpy(arr))
        self.eval()

    @torch.no_grad()
    def forward(self, wav, xyz, corrected=False, return_mics=False):
        w = torch.as_tensor(wav, device=self.cls_tokens.device)
        g = torch.as_tensor(xyz, device=w.device)
        return self.encode(patches(w), geometry(g), corrected, return_mics)

    @torch.no_grad()
    def encode(self, z, mpe, corrected=False, return_mics=False):
        b, t, m, d = z.shape
        assert d == 258 and mpe.shape[-2:] == (m, 256)
        assert t*m+1 <= 5000, "position table exhausted"
        if mpe.ndim == 2:
            mpe = mpe.unsqueeze(0)
        x = z.reshape(b, t*m, d) @ self.proj_layer_kernel + self.proj_layer_bias
        x += mpe.repeat(1, t, 1) if corrected else mpe.repeat_interleave(t, 1)
        x = torch.cat([self.cls_tokens.expand(b, -1, -1), x], 1)
        f = torch.arange(1+t*m, device=x.device)
        x = x + self.sin_embedding_layer_frames_pe[:, (f + m - 1)//m]
        x = x + self.sin_embeddings_pe[:, :x.size(1)]
        cls, mean, mics = [], [], []
        for i in range(5):
            prefix = f"transformer_block_list_{i}_"

            def weight(name):
                return getattr(self, prefix + name)

            def proj(name):
                a = "attention_" + name
                y = x @ weight(a+"_kernel").reshape(256, 1024)
                return (y.view(b, -1, 4, 256) + weight(a+"_bias")).transpose(1, 2)

            def norm(y, j):
                a = f"layer_norm_{j}_"
                return F.layer_norm(y, (256,), weight(a+"scale"), weight(a+"bias"), 1.e-6)

            q, k, v = (proj(t) for t in ("query", "key", "value"))
            if hasattr(F, "scaled_dot_product_attention"):
                y = F.scaled_dot_product_attention(q, k, v)
            else:
                y = ((q @ k.transpose(-1, -2))/16).softmax(-1) @ v
            y = y.transpose(1, 2).reshape(b, -1, 1024)
            y = y @ weight("attention_out_kernel").reshape(1024, 256) + weight("attention_out_bias")
            x = norm(x + y, 1)
            y = F.relu(x @ weight("dense_1_kernel") + weight("dense_1_bias"))
            y = y @ weight("dense_2_kernel") + weight("dense_2_bias")
            x = norm(x + y, 2)
            cls.append(x[:, 0])
            mean.append(x[:, 1:].mean(1))
            if return_mics:
                mics.append(x[:, 1:].reshape(b, t, m, 256).mean(1))
        p = F.relu(x[:, 0] @ self.dense_1_kernel + self.dense_1_bias)
        p = F.relu(p @ self.dense_2_kernel + self.dense_2_bias)
        out = dict(emb=p, cls=torch.stack(cls, 1), mean=torch.stack(mean, 1))
        if return_mics:
            out["mics"] = torch.stack(mics, 1)
        for key, layer in zip(("az", "dist", "el"), ("azimuth", "dist", "elevation")):
            y = p @ getattr(self, f"dense_{layer}_kernel") + getattr(self, f"dense_{layer}_bias")
            out[key] = y.softmax(-1)
        return out
