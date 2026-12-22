"""Policy observes only common backbone state and sparse PCM previews.
A counterfactual is a one-block intervention. The enrollment transition does
not depend on the action. There is no teacher rollout in policy inference."""

import numpy as np
import torch
from torch import nn
from functools import lru_cache
from scipy.special import softmax
from models.recovery import Recovery, Memory, spatial_model, corrected
from models.attention import Attention
from models.spatial import groups, bank, directional, spectrum
from models.scout import scout


@lru_cache(None)
def load_head(name="full_13"):
    c = torch.load(
        "checkpoints/" + name + ".pt", map_location="cpu", weights_only=False
    )
    m = Attention() if c["variant"] == "attention" else Recovery(c["variant"])
    m.load_state_dict(c["model"])
    return m.eval(), c["sel"]["t"]


@lru_cache(None)
def spatial(raw):
    return spatial_model(raw)


@torch.no_grad()
def posterior(model, g, s, p):
    return torch.cat(
        [
            model(*args).transpose(1, 2).sigmoid()
            for args in zip(*[torch.from_numpy(v).split(1024) for v in (g, s, p)])
        ]
    ).numpy()


class State:
    def __init__(self):
        self.m = Memory()

    def common(self, p, h, activity, az, mid, stats):
        # Fixed PhaseCoder branch as independent bearing history. Missing posterior stays uncommitted.
        n = len(p)
        direction = np.roll(az[:, :36], 18, axis=1)
        direction[:, 18] += az[:, 36]
        hist = []
        for i in range(n):
            hist.append(self.m.direction.copy())
            self.m.process(
                p[i : i + 1], h[i : i + 1], direction[i : i + 1], direction[i : i + 1]
            )
        # Caller supplies exactly one block online. Recompute scalar history through second state for batched replay.
        if not hasattr(self, "scalar"):
            self.scalar = Memory()
        slot = self.scalar.process(p, h, direction, direction)
        order = np.argsort(-p.mean(1), axis=1)
        rank = slot[np.arange(n)[:, None], order[:, :3]]
        context = np.c_[
            np.sort(p.mean(1))[:, ::-1][:, :3], softmax(activity, axis=1), h, az, mid
        ].astype("f")
        obs = np.c_[
            stats.reshape(n, -1),
            context[:, :6],
            az.max(1),
            az[:, 37],
            direction.max(1),
            rank.reshape(n, -1),
        ].astype("f")
        return dict(p=p, ctx=context, slot=slot, hist=np.stack(hist), obs=obs)


def condition(common, maps, raw):
    model = spatial(bool(raw))
    with torch.no_grad():
        out = [model(v) for v in torch.from_numpy(maps.astype("f")).split(512)]
        loc, ov = [torch.cat(v).sigmoid().numpy() for v in zip(*out)]
    res = maps[:, :, 4].astype("f") if not raw else np.zeros_like(loc)
    chan = np.stack([loc, maps[:, :, 0], maps[:, :, 1], res], 2)
    extra = np.c_[
        chan.mean(1),
        chan.std(1),
        np.sort(chan, axis=1)[:, [-1, -3, -6, -12]].reshape(len(loc), -1),
        ov,
    ]
    g = np.c_[common["ctx"], extra].astype("f")
    s = common["slot"].copy()
    for i, v in enumerate([loc, res, softmax(10 * loc, axis=1)]):
        s[:, :, 14 + i] = (common["hist"] @ v[:, :, None]).squeeze(-1)
    return g, s, loc


def intervene(common, maps, raw, head="full_13"):
    m, t = load_head(head)
    g, s, loc = condition(common, maps, raw)
    q = posterior(m, g, s, common["p"])
    return corrected(common["p"], q, t), q, loc


class Policy(nn.Module):
    # common action-level rates and a residual utility contrast for each inactive-slot rank
    def __init__(self, contrast=False):
        super().__init__()
        self.contrast = contrast
        self.register_buffer("mu", torch.zeros(84))
        self.register_buffer("sd", torch.ones(84))
        self.net = nn.Sequential(
            nn.Linear(84, 48), nn.SiLU(), nn.Dropout(0.12), nn.Linear(48, 32), nn.SiLU()
        )
        self.risk = nn.Linear(32, 21)
        self.diff = nn.Linear(32, 4 * 4)

    def forward(self, x):
        h = self.net(((x - self.mu) / self.sd).clamp(-5, 5))
        y = self.risk(h)
        c = self.diff(h).view(-1, 4, 4)
        return y[:, 0], y[:, 1:].reshape(-1, 4, 5), c - c.mean(1, keepdim=True)


@torch.no_grad()
def decide(model, x, variant="gain", floor=None):
    miss, y, delta = model(torch.as_tensor(x, dtype=torch.float32))
    rec, damage, false, excess, conf = y.sigmoid().unbind(2)
    # Recoveries that simply fill undercount have no excess penalty.
    cost = 0 if variant == "no_cost" else 0.001
    u = rec - excess - 0.25 * damage - 0.12 * false
    if variant == "no_damage":
        u += 0.25 * damage
    if variant == "no_false":
        u += 0.12 * false
    if variant == "quality":
        u = rec
    if model.contrast:
        u = u.mean(1, keepdim=True) + delta.sum(2)
    a = u.argmax(1)
    if floor is not None:
        a = torch.where(u.amax(1) - cost > floor, a, -1)
    return a.numpy(), u.numpy(), y.sigmoid().numpy(), miss.sigmoid().numpy()


def chosen(x, xyz, common, a):
    # Run ONE fine projection, ONE spatial CNN and ONE recovery head per selected block.
    # Equal-budget comparator retains the same schedule. No access to unselected spectra.
    p = common["p"]
    hyp = p >= 0.5
    loc = np.zeros((len(p), 36), "f")
    q = np.zeros_like(p)
    for j in np.unique(a):
        if j < 0:
            continue
        take = np.flatnonzero(a == j)
        ids = groups(len(xyz), 4)[j // 2]
        z = spectrum(x[take][:, :, ids])
        feat = directional(z, bank(xyz[ids], 0.3 if len(xyz) == 16 else 2.0)).astype(
            "f2"
        )
        subset = {k: v[take] for k, v in common.items()}
        hyp[take], q[take], loc[take] = intervene(subset, feat, j % 2)
    return hyp, q, loc


@lru_cache(None)
def load_policy(name):
    pack = torch.load(
        "checkpoints/" + name + ".pt", map_location="cpu", weights_only=False
    )
    model = Policy(pack["contrast"])
    model.load_state_dict(pack["model"])
    return model.eval(), pack["sel"]["floor"]


def route(model, common, mode="gain", floor=None):
    return decide(model, common["obs"], mode, floor)
