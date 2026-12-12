"""Balanced same-position control for an oracle that observes only registered and active directions."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from controls import response, rms
from language import RESULTS, rows
from manifest import FS, seed
from spatial import write


def waveform(path, start):
    wave, sr = sf.read(path, start=start, frames=2 * FS, dtype="float32")
    assert sr == FS and len(wave) == 2 * FS
    return wave / rms(wave)


def run():
    pairs = [r for r in rows("pairs") if r["split"] == "test"]
    files = defaultdict(list)
    for p in pairs:
        for speaker, path, start in zip((p["weak"], p["strong"]), p["files"], p["starts"]):
            files[speaker].append((path, start))
    for p in pairs:
        a, b = p["weak"], p["strong"]
        fixed, unused = p["decoys"]
        colocated = p["ref_deg"]
        other = (colocated + p["sign"] * 30) % 360
        locations = {a: colocated, b: colocated, fixed: other, unused: (colocated + 180) % 360}
        # Both possible targets are real speakers. Only their voice varies at the shared seat.
        interferer_path, start = files[fixed][0]
        reference = fftconvolve(waveform(interferer_path, start)[:, None], response(other), axes=0)[
            : 2 * FS
        ]
        noise = np.random.default_rng(seed(p["pair"])).normal(
            0, rms(reference[:, 0]) * 10 ** (-35 / 20), reference.shape
        )
        h = response(colocated)
        oracle = json.dumps([sorted(locations.items()), sorted([colocated, other])])
        oracle_hash = hashlib.sha256(oracle.encode()).hexdigest()
        for speaker, path, start in zip((a, b), p["files"], p["starts"]):
            target = fftconvolve(waveform(path, start)[:, None], h, axes=0)[: 2 * FS]
            target *= rms(reference[:, 0]) / rms(target[:, 0])
            mixture = (target + reference + noise).astype("float32")
            row = dict(
                pair=p["pair"],
                speaker=speaker,
                active=sorted([speaker, fixed]),
                positions=locations,
                target_file=path,
                interferer_file=interferer_path,
                measured_sir=20 * np.log10(rms(target[:, 0]) / rms(reference[:, 0])),
                oracle_sha256=oracle_hash,
                waveform_sha256=hashlib.sha256(mixture.tobytes()).hexdigest(),
            )
            yield row, mixture


def acoustic_check(model, device):
    from acoustic import Embedder
    import torch

    torch.set_num_threads(2)
    net = Embedder(model, device)
    pairs = {r["pair"]: r for r in rows("pairs")}
    cache = {}
    with gzip.open(RESULTS / "acoustic-activity.csv.gz", "rt") as f:
        threshold = float(next(r for r in csv.DictReader(f) if r["model"] == model)["threshold"])
    for row, wav in run():
        p = pairs[row["pair"]]
        ids = p["candidates"]
        for speaker in ids:
            path = p["enrollment"][speaker]
            if path not in cache:
                enrollment, sr = sf.read(path, dtype="float32")
                assert sr == FS
                cache[path] = net([enrollment])[0]
        profiles = np.stack([cache[p["enrollment"][s]] for s in ids])
        scores = dict(zip(ids, map(float, net([wav[:, 0]])[0] @ profiles.T)))
        chosen = sorted(s for s, v in scores.items() if v >= threshold)
        # The exact-direction oracle reveals one active identity at the isolated seat
        # and one of the two registrants at the shared seat.
        choice = max((p["weak"], p["strong"]), key=scores.get)
        yield dict(
            pair=row["pair"],
            speaker=row["speaker"],
            waveform_sha256=row["waveform_sha256"],
            model=model,
            threshold=threshold,
            scores=scores,
            active=row["active"],
            chosen=chosen,
            exact=chosen == row["active"],
            shared_seat_choice=choice,
            choice_correct=choice == row["speaker"],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acoustic", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.acoustic:
        selected = json.loads((RESULTS / "selection.json").read_text())["acoustic_panel"]
        write(RESULTS / "spatial-coincident-acoustic.jsonl", acoustic_check(selected, args.device))
    else:
        write(RESULTS / "spatial-coincident-oracle.jsonl", (row for row, wav in run()))
