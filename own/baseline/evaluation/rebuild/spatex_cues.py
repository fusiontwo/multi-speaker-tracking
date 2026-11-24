"""Paired target-direction interventions with the author's inference API at 8 kHz."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf
import torch
from evaluation.metrics import si_sdr
from baselines.spatex.run import UPSTREAM

sys.path.insert(0, str(UPSTREAM))
from pact.inference import extract, load_model


def wav(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != 8000:
        raise ValueError(path)
    return audio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("testset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--samples", type=int, default=128)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    model = load_model(
        UPSTREAM / "configs/spatex_variable.json",
        UPSTREAM / "checkpoints/spatex_variable.pt",
        "cuda",
    )

    def infer(x, xyz, bearing):
        x = torch.tensor(x.T.copy())[None]
        xyz = torch.tensor(xyz)[None]
        return extract(model, x, xyz, bearing).squeeze(0).T.cpu().numpy()

    demo = UPSTREAM / "docs/demo"
    official = {}
    for scene in json.loads((demo / "manifest.json").read_text())["scenes"]:
        folder = demo / "audio" / scene["id"]
        gain = scene["playback_gain"]
        mix = (
            np.column_stack(
                [
                    wav(folder / f"mixture_mic{i + 1}.wav")[:, 0]
                    for i in range(scene["microphones"])
                ]
            )
            / gain
        )
        pred = infer(mix, scene["mic_xyz"], scene["azimuth"])
        author = wav(folder / "spatex_multichannel.wav")
        official[scene["id"]] = {
            "array_channels": mix.shape[1],
            "si_sdr_vs_author_float_ch0": si_sdr(author[:, 0], pred[:, 0]),
            "max_abs_error": float(np.abs(author - pred).max()),
            "repeat_max_abs_error": float(
                np.abs(pred - infer(mix, scene["mic_xyz"], scene["azimuth"])).max()
            ),
        }
    rows = []
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for meta in sorted((a.testset / "meta").glob("*.json"))[: a.samples]:
        d = json.loads(meta.read_text())
        path = meta.with_suffix(".wav").name
        n = d["n_valid_mics"]
        x = wav(a.testset / "mixture" / path)[:, :n]
        ref = wav(a.testset / "target" / path)[:, 0]
        base = si_sdr(ref, x[:, 0])
        effects = {}
        for offset in (0, -15, 15):
            pred = infer(x, d["mic_xyz"][:n], (d["azim_deg"] + offset) % 360)
            effects[str(offset)] = si_sdr(ref, pred[:, 0]) - base
        rows.append(
            dict(scene=meta.stem, sample_seed=d["sample_seed"], si_sdri_db=effects)
        )
    a.output.write_text(
        json.dumps(
            dict(
                official_examples=official,
                testset=a.testset.name,
                rows=rows,
                seconds=time.perf_counter() - start,
                cuda_bytes=torch.cuda.max_memory_allocated(),
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
