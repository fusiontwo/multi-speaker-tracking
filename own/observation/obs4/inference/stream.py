"""Causal PCM interface. Producer owns the arrival clock; consumer owns all model state."""

import numpy as np, torch, time
from models.policy import (
    State,
    chosen,
    decide,
    load_policy,
    load_head,
    posterior,
    corrected,
    spatial,
)
from models.recovery import encode, Memory
from models.spatial import observe, groups
from deployment.scout import Scout


class Streaming:
    def __init__(self, nemo, phase, xyz, mode="m5"):
        self.nemo = nemo
        self.phase = phase
        self.xyz = xyz
        self.mode = mode
        self.scout = Scout()
        self.reset()

    def reset(self):
        self.s = self.nemo.init(1)
        self.policy_state = State()
        self.memory = Memory()
        self.ring = np.zeros((35 * 160, len(self.xyz)), "f")
        self.frames = 0

    @torch.inference_mode()
    def push(self, pcm):
        if pcm.shape != (160, len(self.xyz)):
            raise ValueError("one 10ms frame required")
        self.ring[:-160] = self.ring[160:]
        self.ring[-160:] = pcm
        self.frames += 1
        if self.frames < 33 or (self.frames - 33) % 24:
            return
        start = self.frames - 33
        t = time.perf_counter()
        self.s, d = self.nemo.step(
            self.s, self.ring[None, 0 if start else 320 :, 0].copy(), 2 if start else 0
        )
        t1 = time.perf_counter()
        p = d["p"]
        h, activity = [d[k].mean(1).astype("f2").astype("f") for k in ("h", "activity")]
        x = self.ring[None, 320:4160]
        k = len(self.xyz)
        base = p >= 0.5
        mic = groups(k, 4)[0]
        a = np.array([-1])
        u = np.zeros((1, 4), "f")
        risks = np.zeros((1, 4, 5), "f")
        miss = np.zeros(1, "f")
        az = np.zeros((1, 38), "f")
        mid = np.zeros((1, 256), "f")
        if self.mode not in ("efficient", "nemo"):
            z = self.phase(self.ring[160:4160][:, mic][None].copy(), self.xyz[mic])
            az = z["az"].numpy().astype("f2").astype("f")
            mid = z["mean"][:, 3].numpy().astype("f2").astype("f")
        t2 = time.perf_counter()
        if self.mode == "nemo":
            q = np.zeros_like(p)
            hyp = base
            loc = np.zeros((1, 36))
        elif self.mode in ("m5", "m6"):
            common = self.policy_state.common(
                p, h, activity, az, mid, self.scout.features(x)
            )
            policy, floor = load_policy(self.mode + "_13")
            a, u, risks, miss = decide(policy, common["obs"], floor=floor)
            hyp, q, loc = chosen(x, self.xyz, common, a)
        else:
            mp = observe(x, self.xyz, dist=0.3 if k == 16 else 2.0).astype("f2")
            g, s, loc = encode(p, h, activity, mid, az, mp, spatial(False), self.memory)
            model, tau = load_head(self.mode + "_13")
            q = posterior(model, g, s, p)
            hyp = corrected(p, q, tau)
        # A single confidence per slot. Preserve both native and adapter scores for calibration.
        probability = np.where(hyp & ~base, q, p)[0]
        count = 1 - np.prod(1 - probability, 1)
        solo = sum(
            probability[:, j] * np.prod(1 - np.delete(probability, j, axis=1), 1)
            for j in range(8)
        )
        return dict(
            frame=np.arange(start, start + 24),
            input_through=self.frames,
            slot=np.arange(8),
            activity=hyp[0],
            p=probability,
            base=p[0],
            recovery=q[0],
            overlap_independence=(count - solo).clip(0, 1),
            spatial=loc[0],
            azimuth_deg=10 * loc[0].argmax() if loc.max() > 0 else -1,
            action=a[0],
            utility=u[0],
            miss=miss[0],
            rates=risks[0],
            cache=self.s.spkcache.size(1),
            fifo=self.s.fifo.size(1),
            stages_ms=np.diff([t, t1, t2, time.perf_counter()]) * 1000,
        )
