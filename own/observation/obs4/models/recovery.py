"""Only prediction-time inputs. The current 24 ordered 10 ms frames share one emission deadline."""

import numpy as np
import torch
from torch import nn
from scipy.special import softmax, expit
from training.spatial import Spatial


def spatial_model(raw=False):
    model = Spatial(raw)
    model.load_state_dict(
        torch.load(
            "checkpoints/" + ("raw" if raw else "residual") + ".pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    return model.eval()


def unit(x):
    return x / np.maximum(1e-7, np.linalg.norm(x, axis=-1, keepdims=True))


class Memory:
    def __init__(self):
        self.voice = np.zeros((8, 192), "f")
        self.direction = np.zeros((8, 36), "f")
        self.count = np.zeros(8, "f")
        self.age = np.full(8, 500, "f")
        self.smooth = np.zeros(8, "f")
        self.last = np.zeros(8, "f")

    def process(self, p, h, loc, scout):
        # loc = per-sector activity, scout = TF residual evidence
        avg = p.mean(1)
        hi = p.max(1)
        s = np.sort(avg, axis=1)
        seen = np.zeros((len(p), 8, 10), "f")
        voice = unit(h)
        peak = softmax(loc * 10, axis=1)
        for t in range(len(p)):
            m = self.direction
            seen[t, :, 0] = self.last
            seen[t, :, 1] = self.smooth
            seen[t, :, 2] = np.minimum(self.count, 5) / 5
            seen[t, :, 3] = 1 / (1 + self.age)
            seen[t, :, 4] = self.voice @ voice[t]
            seen[t, :, 5] = m @ loc[t]
            seen[t, :, 6] = m @ scout[t]
            seen[t, :, 7] = m @ peak[t]
            seen[t, :, 8] = m.max(1)
            seen[t, :, 9] = self.count > 0
            self.age += 1
            if s[t, -1] > 0.82 and s[t, -2] < 0.08:
                j = avg[t].argmax()
                a = 0.22 if self.count[j] else 1.0
                self.voice[j] = unit((1 - a) * self.voice[j] + a * voice[t])
                self.direction[j] = (1 - a) * m[j] + a * peak[t]
                self.count[j] = min(self.count[j] + 1, 500)
                self.age[j] = 0
            self.last = p[t, -1].copy()
            self.smooth = 0.76 * self.smooth + 0.24 * avg[t]
        ranks = np.stack(
            [
                avg,
                hi,
                p[:, 0],
                p[:, -1],
                p.std(1),
                np.log(avg + 1e-7),
                (avg == s[:, -1:]),
                (avg == s[:, -2:-1]),
                (avg > 1e-4),
            ],
            2,
        )
        return np.concatenate([ranks, seen], 2).astype("f")


def encode(p, h, activity, mid, az, maps, model, memory):
    p = p.reshape(-1, 24, 8)
    with torch.no_grad():
        out = [model(z) for z in torch.from_numpy(maps.astype("f")).split(512)]
        loc, ov = [torch.cat(v).sigmoid().numpy() for v in zip(*out)]
    raw = model.raw
    residual = maps[:, :, 4].astype("f") if not raw else np.zeros_like(loc)
    slots = memory.process(p, h, loc, residual)
    # rotation-invariant confidence features plus PhaseCoder bottleneck
    a = np.sort(p.mean(1))[:, ::-1]
    chan = np.stack([loc, maps[:, :, 0], maps[:, :, 1], residual], 2)
    ordered = np.sort(chan, axis=1)
    spat = np.concatenate(
        [
            chan.mean(1),
            chan.std(1),
            ordered[:, [-1, -3, -6, -12]].reshape(len(p), -1),
            ov[:, None],
        ],
        1,
    )
    glob = np.concatenate(
        [a[:, :3], softmax(activity, axis=1), h, az, mid, spat], 1
    ).astype("f")
    return glob, slots, loc


def masks(variant):
    # common dense MACs for Full and matched controls
    g = torch.ones(517)
    s = torch.ones(19)
    if variant in ["acoustic", "posterior"]:
        g[198:] = 0
        s[14:18] = 0
    if variant in ["posterior", "no_acoustic"]:
        g[3:198] = 0
        s[13] = 0
    if variant in ["no_intermediate", "late"]:
        g[6:198] = 0
        g[236:492] = 0
    if variant in ["late", "concat"]:
        g[492:] = 0
        s[9:] = 0
    if variant in ["efficient", "no_phase"]:
        g[198:492] = 0
    if variant == "no_memory":
        s[9:] = 0
    if variant == "no_preservation":
        s[14:18] = 0
        g[492:] = 0
    return g, s


class Recovery(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        width = 16 if variant == "efficient" else 48
        gm, sm = masks(variant)
        self.register_buffer("gm", gm)
        self.register_buffer("sm", sm)
        self.register_buffer(
            "idx",
            torch.where(gm > 0)[0] if variant == "efficient" else torch.arange(len(gm)),
        )
        for name, n in [("g", 517), ("s", 19)]:
            self.register_buffer(name + "mean", torch.zeros(n))
            self.register_buffer(name + "std", torch.ones(n))
        self.context = nn.Sequential(
            nn.Linear(len(self.idx), width),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(width, width),
        )
        self.slot = nn.Linear(19, width)
        self.fuse = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 3)
        )

    def fit_norm(self, g, s):
        self.gmean.copy_(g.mean(0))
        self.gstd.copy_(g.std(0).clamp(min=0.005))
        self.smean.copy_(s.mean((0, 1)))
        self.sstd.copy_(s.std((0, 1)).clamp(min=0.005))

    def forward(self, g, s, p):
        x = ((g - self.gmean) / self.gstd).clamp(-4, 4) * self.gm
        u = ((s - self.smean) / self.sstd).clamp(-4, 4) * self.sm
        z = self.fuse(self.slot(u) + self.context(x.index_select(1, self.idx))[:, None])
        return (
            z[:, :, 0, None]
            + (z[:, :, 1, None].sigmoid() + 0.06)
            * torch.logit(p.transpose(1, 2), eps=1e-6)
            + z[:, :, 2, None]
            * torch.linspace(-1, 1, 24, device=p.device)[None, None, :]
        )


def corrected(p, score, t):
    # keep the baseline, and only promote the single most confident missing slot per frame
    active = p >= 0.5
    q = np.where(active, -np.inf, score)
    best = q.argmax(-1)
    add = (np.arange(8) == best[..., None]) & (q >= t)
    return active | add
