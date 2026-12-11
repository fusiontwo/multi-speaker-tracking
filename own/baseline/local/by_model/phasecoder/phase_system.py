"""Waveform-only Small/6M spatial systems and independent, development-fitted speech/count decisions."""

import json
import subprocess
import struct
import sys
from pathlib import Path
import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_reference import R, BASE, OUT
from phase_spatial_feature import spectrum
from phase_spatial_readout import fuse
from scipy.io import wavfile
from scipy.signal import resample_poly
from phase_vad_worker import read_n


class Vad:
    def __init__(self):
        env = BASE / ".artifacts/env/dicow"
        self.path = next(env.glob("lib/python*/site-packages/silero_vad/data/silero_vad_16k_op15.onnx"))
        self.proc = subprocess.Popen(
            [env / "bin/python", "-IBu", Path(__file__).with_name("phase_vad_worker.py"), self.path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def __call__(self, w):
        mono = np.ascontiguousarray(w[:, :, 0], dtype="<f4")
        norm = np.sqrt((mono**2).mean(1))
        g = np.minimum(10.0, 0.05 / np.maximum(norm, 1e-10))
        mono = np.asarray(mono * g[:, None], dtype="<f4")
        self.proc.stdin.write(struct.pack("<I", len(w)) + mono.tobytes())
        self.proc.stdin.flush()
        return np.frombuffer(read_n(self.proc.stdout, len(w) * 32), dtype="<f4").reshape(len(w), 8)

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("Silero VAD worker exited with an error")


def model_pair():
    hp, g, p, rest, u = R.build(R.SMALL)
    p = P.load_params(
        BASE / "local/by_model/phasecoder/training_runs/recovery-20261211/yaw_ce-5120.npz", p
    )
    cu, hm, _, _ = R.import_official()
    bh = hm.HParams()
    bg, b, br = nnx.split(cu.load_model(checkpoint_path=R.tb.CKPT, hparams=bh), nnx.Param, ...)
    scale = json.loads((P.OUT / "spatial-readout.json").read_bytes())["scale"]

    @jax.jit
    def core(w, coords, geo):
        x = u.get_mag_phase_features(w, hparams=hp)
        z = spectrum(x, coords)
        a = R.forward_logits(nnx.merge(g, p, rest), x, geo)[0]
        large = R.forward_logits(nnx.merge(bg, b, br), x, geo)[0]
        return a, large, z

    @jax.jit
    def medium(w, geo):
        return R.forward_logits(nnx.merge(bg, b, br), u.get_mag_phase_features(w, hparams=bh), geo)[0]

    return core, medium, float(scale)


def probs(a):
    from scipy.special import softmax

    return softmax(a, axis=1)


def components(a, b, z, scale):
    def mix(log, pr):
        return np.asarray(fuse(log, pr, scale))

    phys = np.column_stack((z, z[:, 0], np.full(len(z), -100.0, "f4")))
    return dict(small=a, physics=phys, small_physics=mix(a, z), release=b, release_physics=mix(b, z))


def count_features(profile, packets):
    z = profile
    best = z.argmax(1)
    offset = np.abs((np.arange(36)[None, :] - best[:, None] + 18) % 36 - 18)
    second = np.where(offset > 2, z, -1e6).max(1)
    local = (z >= np.roll(z, 1, axis=1)) & (z > np.roll(z, -1, axis=1))
    return np.column_stack(
        [
            z.max(1),
            second,
            z.max(1) - second,
            (local & (z > 1)).sum(1),
            packets.mean(1),
            packets.std(1),
            np.mean(z**3, 1),
            np.mean(z**4, 1),
        ]
    )


def fit_logistic(x, y):
    x = x.astype(float)
    avg = x.mean(0)
    sd = np.maximum(x.std(0), 1e-6)
    x = (x - avg) / sd
    design = np.column_stack([np.ones(len(x)), x])
    y = np.asarray(y, float)

    def objective(w):
        s = design @ w
        return np.sum(np.logaddexp(0, s) - s * y) + 0.5 * np.sum(w[1:] ** 2), design.T @ (
            expit(s) - y
        ) + np.r_[0.0, w[1:]]

    sol = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    assert sol.success, sol.message
    return dict(mean=avg.tolist(), sd=sd.tolist(), weights=sol.x.tolist())


def count_prob(profile, packets, config):
    k = config["count"]
    v = (count_features(profile, packets) - k["mean"]) / k["sd"]
    return expit(k["weights"][0] + v @ np.array(k["weights"][1:]))


def activity(packets):
    return packets.mean(1)


def decisions(profile, packets, config):
    active = activity(packets) >= config["presence_threshold"]
    return active.astype(int) * (
        1 + (count_prob(profile, packets, config) >= config["overlap_threshold"])
    )


def gain_factors(w, activity_score, config):
    rms = np.sqrt(np.mean(w.astype("f8") ** 2, axis=(1, 2)))
    peak = np.max(abs(w), axis=(1, 2))
    cap = 10.0
    r = np.clip(0.056234 / np.maximum(rms, 1e-12), 0.1, cap)
    return dict(
        raw=np.ones(len(w)),
        fixed=np.full(len(w), 10 ** (12 / 20)),
        rms=r,
        peak=np.clip(0.8 / np.maximum(peak, 1e-12), 0.1, cap),
        speech_controlled=np.where(activity_score >= config["presence_threshold"], r, 1.0),
    )


def peak_grid(z, kmax):
    scores = z[:, :36].copy()
    scores[:, 0] = np.maximum(scores[:, 0], z[:, 36])
    angles = []
    for _ in range(kmax):
        i = scores.argmax(1)
        angles.append(i * 10.0 - 180)
        scores[np.abs((np.arange(36)[None, :] - i[:, None] + 18) % 36 - 18) <= 1] = -np.inf
    return np.stack(angles, axis=1)


def spatial_core(model):
    if model == "small_physics":
        hp, g, p, rest, u = R.build(R.SMALL)
        p = P.load_params(
            BASE / "local/by_model/phasecoder/training_runs/recovery-20261211/yaw_ce-5120.npz", p
        )
    else:
        loader, hm, _, u = R.import_official()
        hp = hm.HParams()
        if model == "release_physics":
            g, p, rest = nnx.split(
                loader.load_model(checkpoint_path=R.tb.CKPT, hparams=hp), nnx.Param, ...
            )
        elif model != "physics":
            raise ValueError(f"Unknown spatial model {model}")
    scale = json.loads((P.OUT / "spatial-readout.json").read_bytes())["scale"]

    @jax.jit
    def compute(w, coords, geo):
        x = u.get_mag_phase_features(w, hparams=hp)
        z = spectrum(x, coords)
        if model == "physics":
            return jnp.column_stack([z, z[:, 0], jnp.full(len(z), -100.0)]), z
        a = R.forward_logits(nnx.merge(g, p, rest), x, geo)[0]
        return fuse(a, z, scale), z

    return compute


def infer(w, xyz, vad, core, config):
    """Infer zero to two directions per 250 ms window from PCM and microphone coordinates in metres."""
    coords = np.broadcast_to(xyz, (len(w), *xyz.shape)) if xyz.ndim == 2 else xyz
    m = R.mpe_batch(coords).astype("f4")
    log, z = map(np.asarray, core(w, coords.astype("f4"), m))
    k = decisions(z, vad(w), config)
    angles = peak_grid(log, 2)
    return [angles[i, :count].tolist() for i, count in enumerate(k)]


def normalized_pcm(pcm):
    if pcm.dtype.kind == "i":
        return pcm.astype("f4") / (2.0 ** (pcm.dtype.itemsize * 8 - 1))
    if pcm.dtype == np.uint8:
        return (pcm.astype("f4") - 128.0) / 128.0
    if pcm.dtype.kind == "f":
        return pcm.astype("f4")
    raise ValueError(f"Unsupported WAV sample type {pcm.dtype}")


def main():
    import argparse
    import math

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wav", type=Path)
    ap.add_argument(
        "geometry",
        type=Path,
        help="JSON channel-ordered [x,y,z] coordinates in metres, or object with meters key",
    )
    ap.add_argument("output", type=Path)
    ap.add_argument("--calibration", type=Path, default=OUT / "calibration.json")
    ap.add_argument(
        "--model", choices=["small_physics", "physics", "release_physics"], default="small_physics"
    )
    args = ap.parse_args()
    sr, pcm = wavfile.read(args.wav)
    w = normalized_pcm(pcm)
    geo = json.loads(args.geometry.read_bytes())
    xyz = np.asarray(geo["meters"] if isinstance(geo, dict) else geo, dtype="f4")
    if (
        w.ndim != 2
        or not 3 <= w.shape[1] <= 8
        or xyz.shape != (w.shape[1], 3)
        or not np.isfinite(w).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("A 3–8 channel WAV and matching finite microphone coordinates are required")
    if sr != 16000:
        d = math.gcd(sr, 16000)
        w = resample_poly(w, 16000 // d, sr // d, axis=0)
    n = len(w) // 4000
    cfg = json.loads(args.calibration.read_bytes())
    run = spatial_core(args.model)
    vad = Vad()
    frames = []
    try:
        for i in range(0, n, 32):
            part = w[i * 4000 : min(i + 32, n) * 4000].reshape(-1, 4000, len(xyz))
            angles = infer(part, xyz, vad, run, cfg)
            frames.extend(
                dict(start_s=(i + j) / 4, directions_deg=a, count=len(a)) for j, a in enumerate(angles)
            )
    finally:
        vad.close()
    args.output.write_text(
        json.dumps(dict(model=args.model, frames=frames, unused_tail_samples_16k=len(w) % 4000)) + "\n"
    )


if __name__ == "__main__":
    main()
