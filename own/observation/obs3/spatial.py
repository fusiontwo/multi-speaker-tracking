"""Blind direction estimates, enrollment association and two-source spatial controls."""

import argparse
import itertools
import json
import sys
from functools import lru_cache
import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from controls import ANGLES, SIRS, MICS, mix, response, seats, stems
from language import RESULTS, records, rows
from manifest import HERE, PROPOSAL, FS

sys.path.insert(0, str(PROPOSAL))
from common.data_adapters.audio_features import Array, circular, distance

ARRAY = Array(MICS[:, :2])
FREQ = np.fft.rfftfreq(512, 1 / FS)
BAND = (FREQ >= 300) & (FREQ <= 3200)


def peak_pair(s):
    peaks = find_peaks(np.tile(s, 3))[0]
    idx = peaks[(peaks >= len(s)) & (peaks < 2 * len(s))] - len(s)
    return idx[np.argsort(s[idx])[::-1][:2]]


def match(angles, positions):
    """Assign detections to distinct registered candidates or leave them unmatched."""
    ids = sorted(positions)
    if not len(angles):
        return []
    cost = distance(np.asarray(angles)[:, None], np.array([positions[s] for s in ids])[None, :])
    # A dummy per detection allows a distant track to remain unmatched.
    cost = np.column_stack((cost, np.full((len(angles), len(angles)), 20.000001)))
    a, b = linear_sum_assignment(cost)
    return [ids[j] for i, j in zip(a, b) if j < len(ids) and cost[i, j] <= 20]


@lru_cache(maxsize=2048)
def signature(angle):
    freq = np.fft.rfftfreq(2048, 1 / FS)
    h = np.fft.rfft(response(angle), axis=0, n=2048)
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    return h, freq


def similarity(a, b):
    ha, f = signature(a)
    hb, _ = signature(b)
    rho = abs((ha.conj() * hb).sum(1))
    return {
        name: float(rho[(f >= lo) & (f < hi)].mean())
        for name, lo, hi in [("rho", 300, 3200), ("rho_low", 300, 1000), ("rho_high", 2000, 3200)]
    }


def joint_fit(x, position):
    keys = sorted(position)
    # Independently measured/calibrated transfer functions, as in the UMA-16 two-seat fit.
    h = np.stack([signature(position[s])[0][::4][BAND] for s in keys], axis=-1)
    frames = np.lib.stride_tricks.sliding_window_view(x, 512, axis=0)[::256]
    stft = np.fft.rfft(frames * np.hanning(512), axis=-1)[:, :, BAND].transpose(2, 0, 1)
    cov = np.einsum("ftm,ftn->fmn", stft, stft.conj(), optimize=True)
    scores = {}
    for i, j in itertools.combinations(range(4), 2):
        q, _ = np.linalg.qr(h[:, :, [i, j]])
        scores[i, j] = np.einsum("fmk,fmn,fnk->", q.conj(), cov, q, optimize=True).real
    return [keys[k] for k in max(scores, key=scores.get)]


def report(model, pair, angle, sir, found, **kwargs):
    active = {pair["weak"], pair["strong"]}
    return dict(
        model=model,
        pair=pair["pair"],
        split=pair["split"],
        angle=angle,
        sir=sir,
        weak=int(pair["weak"] in found),
        strong=int(pair["strong"] in found),
        exact=int(active == set(found)),
        false_positives=len(set(found) - active),
        pred=found,
        **kwargs,
    )


def srp(x):
    spectrum = ARRAY.spectrum(ARRAY.phat(x))
    return peak_pair(spectrum), spectrum


def classical():
    for p in rows("pairs"):
        if p["split"] == "train":
            continue
        data = stems(p)
        for angle in ANGLES:
            pos = seats(p, angle)
            rho = similarity(pos[p["weak"]], pos[p["strong"]])
            for sir in SIRS:
                x, _, _ = mix(data, angle, sir)
                peaks, _ = srp(x)
                yield report("SRP-PHAT", p, angle, sir, match(peaks, pos), **rho)
                yield report("Calibrated joint fit", p, angle, sir, joint_fit(x, pos), **rho)


class Neural:
    def __init__(self, device):
        import torch

        self.torch = torch
        self.device = device
        repo = HERE / "assets/neural_srp"
        sys.path.insert(0, str(repo))
        from models.neural_srp import NeuralSrp
        from datasets.mic_pos_utils import prepare_mic_pos, get_all_pairs

        cfg = json.loads((repo / "params.json").read_text())
        self.net = NeuralSrp(64, cfg["neural_srp"]).to(device).eval()
        self.net.load_state_dict(
            torch.load(repo / "checkpoints/neural-srp-multi.bin", weights_only=True, map_location=device)
        )
        coords = torch.tensor(MICS, dtype=torch.float32, device=device)[None]
        idx = get_all_pairs(7, device=device)
        self.i, self.j = idx.T
        self.pos = prepare_mic_pos(coords, idx[None])
        self.window = torch.hann_window(640, device=device)

    def forward(self, wavs):
        # Vectorized release GccExtractor (win=640, hop=320, FFT=1024, centered).
        # Raw GCC is the supported fallback in get_feat_dir when no TAU scaler exists.
        t = self.torch
        x = t.tensor(np.stack(wavs), device=self.device).transpose(1, 2)
        batch, ch, n = x.shape
        with t.inference_mode():
            spec = t.stft(
                x.reshape(-1, n),
                1024,
                320,
                640,
                self.window,
                center=True,
                pad_mode="constant",
                return_complex=True,
            ).reshape(batch, ch, 513, -1)
            cross = spec[:, self.i].conj() * spec[:, self.j]
            cc = t.fft.irfft(t.polar(t.ones_like(cross.real), t.angle(cross)), dim=2)
            feat = t.cat((cc[:, :, -32:], cc[:, :, :32]), dim=2).transpose(2, 3)[
                :, :, : max(5, (n + 319) // 320)
            ]
            pred = self.net({"signal": feat.unsqueeze(-1), "mic_pos": self.pos.expand(batch, -1, -1)})
            xyz = pred["doa_cart"].detach().cpu().numpy()
            prob = pred["activity"].sigmoid().detach().cpu().numpy()
        return xyz, prob

    def predict(self, wavs):
        xyz, act = self.forward(wavs)
        # Two continuous stationary tracks, aligned to the first high-confidence frame before averaging.
        results = []
        for track, weight in zip(xyz, act):
            base = track[np.argmax(weight.mean(axis=1))]
            swapped = ((track - base[None]) ** 2).sum((1, 2)) > ((track[:, ::-1] - base[None]) ** 2).sum(
                (1, 2)
            )
            track[swapped] = track[swapped, ::-1]
            weight[swapped] = weight[swapped, ::-1]
            mean = (track * weight[:, :, None]).sum(0) / np.maximum(1e-8, weight.sum(0)[:, None])
            az = np.rad2deg(np.arctan2(mean[:, 1], mean[:, 0])) % 360
            results.append((az, weight.mean(0)))
        return results


def neural(net):
    for p in rows("pairs"):
        if p["split"] == "train":
            continue
        data = stems(p)
        for angle in ANGLES:
            pos = seats(p, angle)
            rho = similarity(pos[p["weak"]], pos[p["strong"]])
            waves = [mix(data, angle, s)[0] for s in SIRS]
            for sir, (az, act) in zip(SIRS, net.predict(waves)):
                yield report(
                    "Neural-SRP",
                    p,
                    angle,
                    sir,
                    match(az, pos),
                    **rho,
                    directions=az.tolist(),
                    activity=act.tolist(),
                    native_active=match(az[act > 0.5], pos),
                )


def meeting(net=None):
    target = rows("targets")
    en = rows("enrollment")
    for m, meta in records().items():
        if meta["role"] not in ("dev", "test"):
            continue
        x = np.stack([sf.read(f, dtype="float32")[0] for f in meta["channels"]], axis=1)
        enrol = {}
        for s in sorted({e["speaker"] for e in en if e["meeting"] == m}):
            clips = [x[e["lo"] : e["hi"]] for e in en if e["meeting"] == m and e["speaker"] == s]
            if net:
                ang = [az[np.argmax(act)] for clip in clips for az, act in net.predict([clip])]
            else:
                ang = [ARRAY(clip) for clip in clips]
            enrol[s] = float(circular(ang))
        for row in target:
            if row["meeting"] != m:
                continue
            clip = x[row["lo"] : row["hi"]]
            if net:
                if len(clip) < 2000:
                    clip = np.pad(clip, ((0, 2000 - len(clip)), (0, 0)))
                az, act = net.predict([clip])[0]
                scores = {s: float(max(act * np.exp(-distance(az, a) / 20))) for s, a in enrol.items()}
            else:
                peaks, spec = srp(clip)
                scores = {
                    s: float((spec[round(a) % 360] - spec.min()) / max(1e-8, spec.max() - spec.min()))
                    for s, a in enrol.items()
                }
            yield dict(
                uid=row["uid"],
                meeting=m,
                split=meta["role"],
                model="Neural-SRP" if net else "SRP-PHAT",
                pred=max(scores, key=scores.get),
                scores=scores,
            )


def write(path, items):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as out:
        for r in items:
            out.write(json.dumps(r) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["classical", "neural"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--meetings-only", action="store_true")
    a = ap.parse_args()
    net = Neural(a.device) if a.model == "neural" else None
    write(RESULTS / f"spatial-{a.model}-meeting.jsonl", meeting(net))
    if not a.meetings_only:
        write(RESULTS / f"spatial-{a.model}.jsonl", neural(net) if net else classical())
