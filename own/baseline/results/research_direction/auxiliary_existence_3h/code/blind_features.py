"""Inference-only features from microphone PCM and the actual primary/auxiliary waveforms."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import kaldiio
import numpy as np
import webrtcvad
from scipy import signal
from auxlib import TMP, FS
from features import MODEL, BIN, CONF
from signals import stft, voice

EPS = 1.0e-10
A = [
    "voice_cosine",
    "within_aux_voice",
    "within_primary_voice",
    "vad_aux",
    "vad_primary",
    "aux_gain_db",
    "wave_corr",
    "envelope_corr",
    "spectral_cosine",
    "wave_coherence",
    "speech_modulation",
]
S = [
    "scm_similarity",
    "phase_distance",
    "rtf_distance",
    "spatial_concentration_aux",
    "spatial_concentration_primary",
    "cross_array_consistency",
    "independent_pair_distance",
    "phase_dispersion",
    "spatial_stability",
]


def pcm(x):
    return np.clip(np.rint(x * 32768), -32768, 32767).astype("int16")


def cos(a, b):
    return float(np.vdot(a, b).real / max(np.linalg.norm(a) * np.linalg.norm(b), EPS))


def acoustic(y):
    start = perf_counter()
    v = pcm(y)
    p, q = y.T
    vads = [voice(webrtcvad.Vad(2), np.ascontiguousarray(v[:, i])) for i in range(2)]
    z = stft(y)[6:145, :, :100]
    power = abs(z) ** 2
    ep = power.sum(axis=0)
    ep = np.sqrt(ep)
    ec = cos(ep[0] - ep[0].mean(), ep[1] - ep[1].mean())
    denom = (power[:, 0].sum(1) * power[:, 1].sum(1)).clip(EPS)
    coh = abs((z[:, 0] * z[:, 1].conj()).sum(1)) ** 2 / denom
    weights = np.sqrt((power[:, 0].sum(1) * power[:, 1].sum(1)).clip(0))
    cc = signal.correlate(q, p, mode="full", method="fft")
    center = len(p) - 1
    return dict(
        vad_primary=vads[0],
        vad_aux=vads[1],
        aux_gain_db=float(10 * np.log10((np.mean(q * q) + EPS) / (np.mean(p * p) + EPS))),
        wave_corr=float(
            abs(cc[center - 64 : center + 65]).max() / max(np.linalg.norm(p) * np.linalg.norm(q), EPS)
        ),
        envelope_corr=ec,
        spectral_cosine=cos(np.sqrt(power[:, 0].sum(1)), np.sqrt(power[:, 1].sum(1))),
        wave_coherence=float(coh @ weights / max(weights.sum(), EPS)),
        speech_modulation=float(np.std(ep[1]) / (EPS + np.mean(ep[1]))),
        acoustic_base_ms=(perf_counter() - start) * 1000,
    )


def spatial(x, y):
    start = perf_counter()
    z = stft(x)[12:113, :, 1:100:2]
    w = abs(stft(y)[12:113, :, 1:100:2]) ** 2
    # Normalize each output's spectral scale before constructing soft relative TF masks.
    w = w / np.maximum(w.mean((0, 2))[None, :, None], 1.0e-12)
    masks = w / (w.sum(1, keepdims=True) + 1e-8)
    phase = z / np.maximum(abs(z), 1.0e-6)
    i, j = np.triu_indices(7, 1)
    ipd = phase[:, i, :] * phase[:, j, :].conj()

    def signatures(sl):
        wt = masks[:, :, sl]
        return np.einsum("fbt,fpt->bfp", wt, ipd[:, :, sl]) / np.maximum(wt.sum(2).T[:, :, None], 1.0e-6)

    sign = signatures(slice(None))
    h1 = signatures(slice(0, 25))
    h2 = signatures(slice(25, None))
    mats = []
    for m in masks.transpose(1, 0, 2):
        c = (z * m[:, None]) @ z.conj().transpose(0, 2, 1)
        c /= np.maximum(c.trace(axis1=1, axis2=2).real[:, None, None], 1.0e-9)
        mats.append(c)
    u, v = mats
    d = abs(sign[0] - sign[1])
    nd = lambda a, b: float(np.mean(abs(a - b)))
    angular = 1 - np.real(sign[0] * sign[1].conj()) / np.maximum(abs(sign[0] * sign[1]), 1e-7)
    # Disjoint, interleaved mic-pair groups yield two measurements of separation between signatures.
    near = i == 0
    far = (i > 0) & (((i + j) % 2) == 1)
    v0 = d[:, near].mean()
    v1 = d[:, far].mean()
    return dict(
        scm_similarity=cos(u, v),
        phase_distance=float(angular.mean()),
        rtf_distance=nd(
            u[:, :, 0] / np.maximum(u[:, 0, 0].real[:, None], 0.01),
            v[:, :, 0] / np.maximum(v[:, 0, 0].real[:, None], 0.01),
        ),
        spatial_concentration_aux=float(abs(sign[1]).mean()),
        spatial_concentration_primary=float(abs(sign[0]).mean()),
        cross_array_consistency=float(min(v0, v1) / (max(v0, v1) + 1e-6)),
        independent_pair_distance=float(v1),
        phase_dispersion=float(d.std()),
        spatial_stability=nd(h1[1], h2[1]),
        spatial_ms=(perf_counter() - start) * 1000,
    )


class Embeddings:
    def __init__(self, root):
        self.net = Path(root) / "extract.raw"
        subprocess.run(
            [
                BIN / "nnet3-copy",
                "--nnet-config=" + str(MODEL / "extract.config"),
                MODEL / "final.raw",
                self.net,
            ],
            check=True,
            stderr=subprocess.DEVNULL,
        )
        self.mean = kaldiio.load_mat(str(MODEL / "mean.vec"))
        self.proj = kaldiio.load_mat(str(MODEL / "transform.mat"))

    def batch(self, clips):
        start = perf_counter()
        with TemporaryDirectory(dir=TMP) as temp:
            folder = Path(temp)
            with kaldiio.WriteHelper("ark:" + str(folder / "wave")) as out:
                for i, y in enumerate(clips):
                    for j in [0, 1]:
                        full = pcm(y[:, j])
                        for k, v in enumerate([full, full[: FS // 2], full[FS // 2 :]]):
                            out(f"i{i}c{j}p{k}", (FS, np.ascontiguousarray(v)))
            ark = lambda name: "ark:" + str(folder / name)
            # Calibration and live requests must give identical vectors independent of other clips in an ark.
            commands = [
                ["compute-mfcc-feats", "--config=" + str(CONF), "--dither=0", ark("wave"), ark("mfcc")],
                [
                    "apply-cmvn-sliding",
                    "--norm-vars=false",
                    "--center=true",
                    "--cmn-window=300",
                    ark("mfcc"),
                    ark("cmn"),
                ],
                [
                    "nnet3-xvector-compute",
                    "--use-gpu=no",
                    "--min-chunk-size=20",
                    "--chunk-size=400",
                    str(self.net),
                    ark("cmn"),
                    ark("emb"),
                ],
            ]
            for name, *args in commands:
                subprocess.run(
                    [BIN / name, *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            with kaldiio.ReadHelper(ark("emb")) as reader:
                feat = dict(reader)

        def vector(key):
            a = self.proj @ (feat[key] - self.mean)
            return a / max(np.linalg.norm(a), EPS)

        ans = []
        for i in range(len(clips)):
            xs = [[vector(f"i{i}c{j}p{k}") for k in range(3)] for j in [0, 1]]
            ans.append(
                dict(
                    voice_cosine=cos(xs[0][0], xs[1][0]),
                    within_aux_voice=cos(*xs[1][1:]),
                    within_primary_voice=cos(*xs[0][1:]),
                )
            )
        share = 1000 * (perf_counter() - start) / len(clips)
        for r in ans:
            r["embedding_ms"] = share
        return ans
