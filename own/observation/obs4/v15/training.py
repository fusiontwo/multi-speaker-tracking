"""Supervised heads only. Receives completed observations from frozen streaming runs."""

import time

import numpy as np
import torch

from . import spatial as sp
from .adapters import Backend, features
from .core import Config, Engine
from .metrics import audible_frames, events, match, recovered_waveform, waveform
from .net import VARIANTS, MissNet, Utility, action_loss, miss_loss
from .verify import duplicate_score


def candidate_reference(y, aligned, images):
    """One true missing source per action. Prefer more missed frames, then lower power."""
    missing = y & ~aligned
    counts = missing.sum(0)
    ids = np.flatnonzero(counts)
    if not len(ids):
        return None
    return min(ids, key=lambda i: (-counts[i], float(np.mean(images[i] ** 2))))


def recovery_target(wave, images, mixture, missing, source, criteria=None):
    """Fraction of the missed frames recovered by the ungated filter."""
    if source is None:
        return 0.0
    missed = missing[:, source]
    recovered = 0
    for lo, hi in events(missed):
        sl = slice(160 * lo, 160 * hi)
        q = waveform(wave[sl], images[source, sl], mixture[sl], images[1 - source, sl])
        if recovered_waveform(q, criteria or Config()):
            recovered += int(audible_frames(wave[sl]).sum())
    return recovered / max(1, int(missed.sum()))


def action_targets(s, xyz, images, mixture, history, c, rng, y, aligned, base, support):
    """Train only. Score the actually unassigned speaker, including false-add negatives."""
    y = y & support[:, None]
    b = candidate_reference(y, aligned, images)
    missing = y & ~aligned
    out = []
    valid = np.any(abs(s.x) > 0, axis=(0, 1))
    if valid.sum() < 2 or not valid[0]:
        return out
    for action in sp.choices(s, xyz, valid, c.k, "dynamic", rng):
        start = time.monotonic_ns()
        x, w, _ = sp.separate(s, xyz, action, history, c.residual_only, c.loading)
        wave, _ = sp.render(x, w, 0, 3840)
        wave *= np.repeat(support, 160)
        ms = (time.monotonic_ns() - start) / 1e6
        harm = duplicate_score(base, wave, c.duplicate_lag) >= c.max_copy
        recovered = (
            0.0 if harm else recovery_target(wave, images, mixture, missing, b, c)
        )
        false = (b is None and np.mean(wave**2) > sp.EPS) or harm
        out.append((action.features, [float(recovered), float(harm), float(false), ms]))
    return out


def collect(row, c, frozen):
    from dataclasses import replace

    from data.scenes import render

    scene = render(row, images=True, fixed_gain=True, reference=c.ref)
    c = replace(c, detector="probe", policy="skip")
    xyz = scene["xyz"]
    g, _ = c.groups(len(xyz))
    rows = []
    actions = []
    history = None
    rng = np.random.default_rng(c.seed)
    # No access to Y, clean images or any future label inside the streaming callback.
    e = Engine(
        c, Backend(c, frozen, xyz, collect=lambda a, s: rows.append((a, s))), xyz
    )
    packets = []
    for start in range(0, len(scene["x"]), 3840):
        packets.extend(e.push(scene["x"][start : start + 3840].astype("f"), start, 0))
    packets.extend(e.flush())
    if len(rows) != len(packets) or len(rows) * 24 != len(scene["y"]):
        raise ValueError("missing training observation")
    p = np.concatenate([a.p for a, s in rows]) >= c.threshold
    y = scene["y"]
    aligned, _ = match(y, p)
    target = (y & ~aligned).any(1).reshape(-1, 8).any(1)
    for j, ((_, s), packet) in enumerate(zip(rows, packets)):
        history = (
            s.covariance if history is None else 0.9 * history + 0.1 * s.covariance
        )
        if len(packet.audio) != 1:
            continue
        sl = slice(packet.start, packet.end)
        fr = slice(j * 24, (j + 1) * 24)
        actions.extend(
            action_targets(
                s,
                xyz[g],
                scene["images"][:, sl, c.ref],
                scene["x"][sl, c.ref],
                history,
                c,
                rng,
                y[fr],
                aligned[fr],
                next(iter(packet.audio.values())),
                next(iter(packet.activity.values())) >= c.threshold,
            )
        )
    data = {
        name: [np.concatenate(v) for v in zip(*(features(a, s, name) for a, s in rows))]
        for name in VARIANTS
    }
    return data, target, actions


def train(root, cfg, c, frozen, splits):
    torch.manual_seed(c.seed)
    params = cfg["training"]
    # Reuse expensive frozen outputs across all heads and epochs, bounded scene cache on disk.
    cache = root / "train_cache"
    cache.mkdir()
    for split in ("train", "dev"):
        for j, row in enumerate(splits[split]):
            data, y, u = collect(row, c, frozen)
            arrays = {
                f"{name}_{i}": x for name, vs in data.items() for i, x in enumerate(vs)
            }
            np.savez(
                cache / f"{split}_{j}.npz",
                **arrays,
                y=y,
                xu=np.array([x for x, t in u]).reshape(-1, 23),
                yu=np.array([t for x, t in u]).reshape(-1, 4),
            )
    for name in [*VARIANTS, "utility"]:
        net = (
            Utility(c.width) if name == "utility" else MissNet(c.width, c.hidden)
        ).to(frozen.device)
        opt = torch.optim.AdamW(net.parameters(), lr=params["learning_rate"])
        best = float("inf")
        for epoch in range(params["epochs"]):
            for split in ("train", "dev"):
                fit = split == "train"
                net.train(fit)
                losses = []
                with torch.set_grad_enabled(fit):
                    for j in range(len(splits[split])):
                        with np.load(cache / f"{split}_{j}.npz") as d:

                            def tensor(key):
                                return torch.as_tensor(
                                    d[key], dtype=torch.float32, device=frozen.device
                                )

                            if name == "utility":
                                if not len(d["xu"]):
                                    continue
                                loss = action_loss(net(tensor("xu")), tensor("yu"))
                            else:
                                y = tensor("y")[None]
                                pred = net(
                                    *(tensor(f"{name}_{k}")[None] for k in range(5))
                                )[0]
                                loss = miss_loss(
                                    pred,
                                    y,
                                    torch.ones_like(y),
                                    params["positive_weight"],
                                )
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite loss")
                        if fit:
                            opt.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                            opt.step()
                        losses.append(loss.item())
                if not losses:
                    raise ValueError("no labels")
                if not fit and np.mean(losses) < best:
                    best = float(np.mean(losses))
                    torch.save(
                        dict(
                            name=name,
                            width=c.width,
                            hidden=c.hidden,
                            epoch=epoch,
                            dev_loss=best,
                            weights=net.state_dict(),
                        ),
                        root / f"{name}.pt",
                    )
