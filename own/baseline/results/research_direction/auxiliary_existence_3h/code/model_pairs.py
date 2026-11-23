"""Frozen SpatialNet and native MC/NSD/MVDR output crops. Stream a single recording at a time via stdout."""

import contextlib
import importlib
import io
import struct
import sys
from time import perf_counter
from pathlib import Path
import kaldiio
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from auxlib import OUT, MCA, SPATIAL, FS, read, digest
from baselines.spatialnet.system import load_trained
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
from baselines.mca_dcf_ds.continuous_mc import valid_starts, select_roster
from baselines.mca_dcf_ds.repair_spatial_transfer import TransferredMC
from baselines.mca_dcf_ds.author_mvdr import beamform
from experiments.notsofar_adapted_separation import invert_interior
from experiments import notsofar_precursor as native_nsd


def load_models():
    assert digest(SPATIAL) == "c8171efb401ba7e7f436bb48d392921a28e8bd41c6c8a3ef5fd8178838a50c8c"
    assert digest(MCA) == "e17ed3e672e7b2430b0efe72dee44f871ff232061b1e4d20db9b85e9b9bf8360"
    s, _ = load_trained(str(SPATIAL), "cuda")
    s.eval()
    weight = torch.load(MCA, map_location="cpu", weights_only=True, mmap=True)
    assert weight["feature_profile"] == "sc_magnitude_mvn" and weight["protocol_sha256"] == digest(
        MCA.parent / "protocol.json"
    )
    model = TransferredMC(channels=7, speakers=4, conformer_config=weight["conformer"])
    model.load_state_dict(weight["mc"], strict=True)
    nsd, _ = load_predecessor_nsd(native_nsd.PARENT)
    nsd.load_state_dict(weight["nsd"], strict=True)
    stft = (
        importlib.import_module(
            "css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature"
        )
        .STFT(1024, 256, window="hann", normalize=True)
        .cuda()
    )
    with kaldiio.ReadHelper("ark:" + native_nsd.BANK) as bank:
        data = np.stack([v for _, v in bank]).reshape(-1, 100)
    return s, model.cuda().eval(), nsd.eval(), data, stft


def crop_mc(handle, blocks, prob, mc, stft):
    length = len(handle)
    width = 204800
    hop = 102400
    fft = 1024
    step = 256
    assert abs(prob.shape[1] * 160 - length) < 640
    total = np.zeros((len(blocks), len(prob), FS), np.float32)
    count = np.zeros_like(total, dtype=np.int8)
    max_roundtrip = 0
    used = 0
    for first in valid_starts(length, width, hop, fft):
        end = min(length, first + width - 2 * fft)
        subset = np.flatnonzero((blocks * FS < end) & ((blocks + 1) * FS > first))
        if not len(subset):
            continue
        used += 1
        start = first - fft
        lo = max(start, 0)
        hi = min(length, start + width)
        x = np.zeros((width, 7), np.float32)
        handle.seek(lo)
        x[lo - start : hi - start] = handle.read(hi - lo, dtype="float32")
        with torch.inference_mode():
            z = torch.complex(*stft(torch.from_numpy(x.T.copy()).cuda()[None], cplx=True))
            centers = start + fft // 2 + np.arange(z.shape[-1]) * step
            ok = (centers >= 0) & (centers < length)
            p = np.zeros((len(prob), len(centers)), np.float32)
            p[:, ok] = prob[:, np.minimum(centers[ok] // 160, prob.shape[1] - 1)]
            ids = select_roster(p, 4)
            act = np.zeros((4, len(centers)), np.float32)
            act[: len(ids)] = p[ids]
            masks = mc(z.permute(0, 1, 3, 2), torch.from_numpy(act).cuda()[None])
            X = z[0].cpu().numpy().astype(np.complex128)
            Y, _ = beamform(
                X,
                masks["speech_masks"][0].cpu().numpy().astype(float),
                masks["noise_mask"][0, None].cpu().numpy().astype(float),
            )
        wav = invert_interior(np.concatenate([X[:1], Y[: len(ids)]]), fft, step)
        assert end - first == min(length - first, wav.shape[1])
        residual = float(abs(wav[0, : end - first] - x[fft : fft + end - first, 0]).max())
        assert residual < 2e-5
        max_roundtrip = max(residual, max_roundtrip)
        for j in subset:
            b = int(blocks[j]) * FS
            l = max(first, b)
            r = min(end, b + FS)
            total[j, ids, l - b : r - b] += wav[1:, l - first : r - first]
            count[j, ids, l - b : r - b] += 1
    out = []
    key = []
    for j, buf in enumerate(total):
        buf = np.divide(buf, np.maximum(count[j], 1))
        chosen = np.argsort(-np.mean(buf**2, axis=1), kind="stable")[:2]
        if len(chosen) < 2:
            out.append(np.full((2, FS), np.nan, "float32"))
            key.append([-1, -1])
            continue
        out.append(buf[chosen])
        key.append(chosen)
    return np.stack(out), np.asarray(key), used, max_roundtrip


def main():
    out = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
        torch.set_num_threads(2)
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        s, mc, nsd, bank, stft = load_models()
        sessions = read(OUT / "recordings.json")
        anchors = pd.read_csv(OUT / "anchors.csv")
        for sid, v in anchors[anchors.extra_models].groupby("session", sort=True):
            row = sessions[sid]
            blocks = v.block.to_numpy()
            wave = []
            ids = []
            ts = perf_counter()
            with sf.SoundFile(row["raw"][0]) as h:
                for block in blocks:
                    end = (int(block) + 1) * FS
                    start = max(0, end - 4 * FS)
                    h.seek(start)
                    x = h.read(end - start, dtype="float32").T
                    x = np.pad(x, ((0, 0), (4 * FS - x.shape[1], 0)))
                    y = (
                        s(torch.from_numpy(np.ascontiguousarray(x)).cuda()[None])[0, :, -FS:]
                        .cpu()
                        .numpy()
                    )
                    order = np.argsort(-np.mean(y**2, axis=1), kind="stable")
                    wave.append(y[order])
                    ids.append(order)
                spatial_s = perf_counter() - ts
                ts = perf_counter()
                front = Path(row["native_front"])
                meta = read(front / "metadata.json")
                assert (
                    meta["conditioning"] == "estimated"
                    and Path(meta["audio_path"]).resolve() == Path(row["raw"][0]).resolve()
                )
                a, _, _, _ = native_nsd.infer(front, nsd, bank)
                other, mc_ids, windows, error = crop_mc(h, blocks, a["probabilities"], mc, stft)
            buf = io.BytesIO()
            np.savez(
                buf,
                session=sid,
                blocks=blocks,
                spatial=np.asarray(wave),
                mc=other,
                spatial_slots=ids,
                mc_slots=mc_ids,
                model_s=[spatial_s, perf_counter() - ts],
                windows=windows,
                roundtrip=error,
                frontend_sha=digest(front / "features.npz"),
            )
            payload = buf.getvalue()
            out.write(struct.pack("<Q", len(payload)))
            out.write(payload)
            out.flush()


if __name__ == "__main__":
    main()
