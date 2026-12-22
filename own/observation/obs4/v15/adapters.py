"""Lazy adapters to the local frozen implementations."""

import numpy as np

from .core import BackendOutput


def cache_transition(aosc, fifo):
    """NeMo synchronous 3+1 step. The right-context step never enters the FIFO."""
    if not (0 <= fifo <= 264 and 0 <= aosc <= 264):
        raise ValueError("invalid cache lengths")
    fifo += 3
    moved = 222 if fifo > 264 else 0
    return min(264, aosc + moved), fifo - moved, moved, aosc + moved > 264


class Frozen:
    def __init__(self, device):
        from models.nemo import Nemotron
        from models.phase import PhaseCoder

        self.device = device
        self.nemo = Nemotron("0.32", device)
        s = self.nemo.s
        fields = {
            "chunk_len": 3,
            "chunk_left_context": 0,
            "upsample_factor": 8,
            "chunk_right_context": 1,
            "fifo_len": 264,
            "spkcache_len": 264,
            "spkcache_update_period": 222,
            "n_spk": 8,
        }
        for name, value in fields.items():
            if getattr(s, name) != value:
                raise ValueError(name)
        if (
            not self.nemo.m.streaming_mode
            or not self.nemo.m.high_resolution
            or self.nemo.m.output_subsampling_factor != 1
            or self.nemo.m.encoder.subsampling_factor != 8
            or s.encoder_proj is None
            or s.activity_head is None
        ):
            raise ValueError(
                "requires streaming Nemotron-3 with auxiliary activity head"
            )
        self.handle = s.encoder_proj.register_forward_pre_hook(self._encoder)
        self.pc = PhaseCoder().to(device).eval()

    def _encoder(self, module, args):
        self.encoded = args[0]

    def phase(self, x, xyz):
        import torch

        from models.phase import geometry, patches

        with torch.inference_mode():
            z = patches(torch.as_tensor(x[None], device=self.device))
            mpe = geometry(torch.as_tensor(xyz, device=self.device))
            frames = 1 + (len(x) + 127) // 128
            if (
                z.shape != (1, frames, len(xyz), 258)
                or mpe.shape != (len(xyz), 256)
                or self.pc.proj_layer_kernel.shape != (258, 256)
            ):
                raise ValueError("PhaseCoder tokens")
            out = self.pc.encode(z, mpe)
            ret = {}
            for k, d in [("az", 38), ("dist", 13), ("el", 18), ("emb", 256)]:
                if out[k].shape != (1, d):
                    raise ValueError("PhaseCoder output shape: " + k)
                a = out[k][0].cpu().numpy().copy()
                if (
                    a.shape != (d,)
                    or not np.isfinite(a).all()
                    or (
                        k != "emb"
                        and (
                            np.any((a < 0) | (a > 1))
                            or not np.isclose(a.sum(), 1, atol=1e-5)
                        )
                    )
                ):
                    raise ValueError(k)
                ret[k] = a
            return ret


def features(a, s, variant):
    p = a.p.reshape(3, 8, 8)
    aux = (
        np.zeros((3, 3), "f")
        if a.auxiliary is None
        else a.auxiliary.reshape(3, 8, 3).mean(1)
    )
    pc = a.phase if variant in ("full", "phase", "no_residual") else None
    spatial = s.features.copy()
    if variant in ("phase", "acoustic"):
        spatial.fill(0)
    if variant in ("traditional", "no_residual"):
        spatial[8:] = 0
    z = np.r_[spatial, np.r_[pc["emb"], pc["az"]] if pc else np.zeros(294, "f")]
    mask = np.array(
        [
            1,
            variant not in ("acoustic", "phase"),
            pc is not None,
            a.auxiliary is not None,
            0,
            0.08,
        ],
        "f",
    )
    timing = np.tile(mask, (3, 1))
    if a.cache:
        # Source age at the actual model cutoff, not CPU time spent on the block.
        end = a.cache["input_samples"] - a.cache["right_samples"]
        timing[:, 4] = (
            a.cache["input_samples"] - np.minimum(end, np.arange(1, 4) * 1280)
        ) / 16000
        # The traditional spatial STFT uses up to 160 received right samples.
        # PhaseCoder ends at the body. Use the newest observed spatial input.
        lookahead = min(160, a.cache["right_samples"]) if mask[1] else 0
        timing[:, 5] = (
            (a.cache["right_samples"] - lookahead) / 16000
            if (mask[1] or mask[2])
            else 0
        )
    return p, a.h, aux, np.tile(z, (3, 1)), timing


class Backend:
    def __init__(self, c, frozen, xyz, net=None, collect=None):
        self.c = c
        self.f = frozen
        self.net = net
        self.collect = collect
        g, _ = c.groups(len(xyz))
        self.phase_ids = [g.index(i) for i in c.phase]
        self.xyz = xyz[list(c.phase)]

    def reset(self):
        self.state = self.f.nemo.init(1)
        self.hist = np.zeros(320, "f")
        self.pc_hist = np.zeros((160, len(self.phase_ids)), "f")
        self.gru = self.prev = None
        self.pos = 0
        self.previous_pc_valid = False

    def observe(self, g, n, valid):
        # The upstream helper normally consumes one extra safety hop. Never read it.
        pcm = np.r_[self.hist, g[:, 0], np.zeros(5280 - len(g), "f")]
        old_aosc, old_fifo = self.state.spkcache.size(1), self.state.fifo.size(1)
        start = old_aosc + old_fifo
        aosc, fifo, moved, compressed = cache_transition(old_aosc, old_fifo)
        if not valid[0] or valid.sum() < 2:
            self.gru = self.prev = None
        self.f.encoded = None
        self.state, r = self.f.nemo.step(self.state, pcm[None], 2)
        if self.f.encoded is None:
            raise RuntimeError("encoder_proj hook did not run")
        if self.f.encoded.shape != (1, start + 4, 512):
            raise ValueError("unaligned Nemotron cache/body/right context")
        if (self.state.spkcache.size(1), self.state.fifo.size(1)) != (aosc, fifo):
            raise ValueError("incorrect FIFO/AOSC update")
        h = self.f.encoded[0, start : start + 3].cpu().numpy().copy()
        self.f.encoded = None
        if (
            h.shape != (3, 512)
            or r["p"].shape != (1, 24, 8)
            or r["logits"].shape != (1, 24, 8)
            or r["activity"].shape != (1, 24, 3)
            or r["h"].shape != (1, 24, 192)
        ):
            raise ValueError("Nemotron resolution")
        if not all(np.isfinite(v).all() for v in [h, *r.values()]):
            raise ValueError("invalid acoustic output")
        if not np.allclose(
            r["p"], 1 / (1 + np.exp(-np.clip(r["logits"], -50, 50))), atol=1e-5
        ):
            raise ValueError("posterior/logit mismatch")
        self.hist = pcm[3840:4160].copy()
        body = np.pad(g[:n, self.phase_ids], ((0, 3840 - n), (0, 0)))
        pc = None
        if (
            self.c.detector in ("full", "phase", "no_residual", "probe")
            and valid[self.phase_ids].all()
        ):
            pc = self.f.phase(np.vstack([self.pc_hist, body]), self.xyz)
        self.pc_hist = (
            body[-160:].copy() if pc is not None else np.zeros_like(self.pc_hist)
        )
        cache = dict(
            fifo=self.state.fifo.size(1),
            aosc=self.state.spkcache.size(1),
            frames=list(range(self.pos, self.pos + n, 1280)),
            encoder_hook="encoder_proj.input",
            prior_cache_steps=start,
            prior_fifo=old_fifo,
            prior_aosc=old_aosc,
            moved_to_aosc=moved,
            compression=compressed,
            phase_frames=(1 + (len(body) + 160 + 127) // 128)
            if pc is not None
            else None,
            right_samples=len(g) - n,
            zero_pad=5280 - len(g),
            phase_left_pad=0 if self.previous_pc_valid else 160,
            phase_channels=list(self.c.phase),
            input_samples=len(g),
        )
        if self.c.debug:
            cache.update(
                encoder_shape=list(h.shape),
                pre_head_shape=list(r["h"].shape),
                logits=r["logits"][0].tolist(),
                aux=r["activity"][0].tolist(),
            )
            if pc is not None:
                cache["phase"] = {k: v.tolist() for k, v in pc.items()}
        self.previous_pc_valid = pc is not None
        self.pos += n
        return BackendOutput(r["p"][0], h, r["activity"][0], pc, cache)

    def detect(self, a, s):
        c = self.c
        if self.collect is not None:
            self.collect(a, s)
        if c.detector in ("off", "probe"):
            return np.zeros(3)
        if c.detector == "activity":
            return (a.auxiliary.argmax(-1) == 2).reshape(3, 8).mean(1)
        if c.detector == "simple":
            return (
                0.5 * np.sort(a.p, axis=1)[:, -2].reshape(3, 8).max(1)
                + 0.5 * s.features[9]
            )
        if self.net is None:
            raise RuntimeError("trained MissNet required")
        import torch

        with torch.inference_mode():
            vals = [
                torch.as_tensor(v[None], device=self.f.device)
                for v in features(a, s, c.detector)
            ]
            logit, self.gru, self.prev = self.net(*vals, self.gru, self.prev)
            return logit[0].sigmoid().cpu().numpy()


class SpeakerEncoder:
    """Optional, explicitly exported local TorchScript encoder [B,1,N] -> [B,D]."""

    def __init__(self, path, device):
        import torch

        self.device = device
        self.model = torch.jit.load(path, map_location=device).eval()
        self.dimension = None

    def __call__(self, wave):
        import torch

        with torch.inference_mode():
            pcm = torch.as_tensor(wave, dtype=torch.float32, device=self.device)
            # Crop to received samples, pad on the left for encoders requiring >= 1 s.
            pcm = torch.nn.functional.pad(pcm, (max(0, 16000 - len(wave)), 0))
            y = self.model(pcm[None, None]).cpu().numpy()
            if (
                y.ndim != 2
                or y.shape[0] != 1
                or not np.isfinite(y).all()
                or (self.dimension is not None and y.shape[1] != self.dimension)
            ):
                raise ValueError("speaker encoder contract")
            self.dimension = y.shape[1]
            return y[0] / max(1e-8, np.linalg.norm(y))
