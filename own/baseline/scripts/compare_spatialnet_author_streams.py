"""Measure waveform agreement with both corresponding author outputs on the ten published mixtures."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from baselines.spatialnet.infer_milestone import extract, load
from baselines.spatialnet.system import load_trained, paper_config
from common.file_hash import sha256_file
from experiments.spatialnet_author_demos import ASSET, OUT, inputs, similarity, valid
from experiments.spatialnet_paper_streams import WEIGHTS


def agreement(published, local):
    a = np.asarray(published, dtype=np.float64)
    b = np.asarray(local, dtype=np.float64)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    power = np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
    corr = np.divide(np.abs(a @ b.T), power, out=np.zeros_like(power), where=power > 0)
    active = np.linalg.norm(a, axis=1) > 0
    if not active.any():
        raise ValueError("Both published streams are silent")
    perm = max(((0, 1), (1, 0)), key=lambda p: corr[[0, 1], p][active].sum())
    values = [float(corr[i, perm[i]]) if active[i] else None for i in range(2)]
    return dict(permutation=list(perm), abs_pearson=values,
                mean_abs_pearson=float(corr[[0,1], perm][active].mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("milestone", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous-milestone", type=Path, help="Default is the 10,000-update Small model")
    parser.add_argument("--size", choices=("small","large"), default="small")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    new, proof = load(args.milestone, "cpu")
    if args.previous_milestone:
        old, previous = load(args.previous_milestone, "cpu")
    else:
        old = load_trained(WEIGHTS[10000], "cpu")[0].eval()
        previous = dict(updates=10000,checkpoint_sha256=sha256_file(WEIGHTS[10000]))
    expected_architecture = paper_config(args.size)["architecture"]
    if (any(m.config["architecture"] != expected_architecture for m in (old,new))
            or previous["updates"] >= proof["updates"]):
        raise ValueError("Both checkpoints must match the published architecture and increase in update count")
    protocol = json.loads((OUT/"protocol.json").read_text())
    matches = OUT/"matched.jsonl"
    if sha256_file(matches) != protocol["inputs_sha256"]:
        raise ValueError("Changed original mixture registrations")
    registered = [r for line in matches.read_text().splitlines() if (r:=json.loads(line))["scope"] == "author_anchor"]
    if sorted(r["example"] for r in registered) != list(range(1, 11)):
        raise ValueError("Missing an author example")
    original = inputs()
    rows = {}
    for r in registered:
        i = r["example"]
        mix = Path(original[r["key"]]["path"])
        raw = ASSET/f"LibriCSS_{i}_mix.wav"
        outputs = [ASSET/f"LibriCSS_{i}_{args.size}_{j}.wav" for j in range(2)]
        if sha256_file(mix) != r["raw_source_sha256"] or any(sha256_file(x) != protocol["waves"][str(x)] for x in [raw, *outputs]):
            raise ValueError("Different release audio")
        wave, sr = sf.read(mix, always_2d=True, dtype="float32")
        pub_mix, pr = sf.read(raw, always_2d=True, dtype="float32")
        measures = similarity(wave, pub_mix)
        if sr != pr or wave.shape != pub_mix.shape or not valid(measures):
            raise ValueError("Author excerpt not aligned to original seven-mic clock")
        targets = []
        for path in outputs:
            stream, rate = sf.read(path)
            if rate != sr or stream.shape != (len(wave),):
                raise ValueError("Published output clock mismatch")
            targets.append(stream)
        predictions = {}
        for updates, model in [(previous["updates"], old), (proof["updates"], new)]:
            streams, schedule = extract(model, wave, sr, "cpu")
            predictions[updates] = dict(agreement=agreement(targets, streams),
                waveform_sha256=[hashlib.sha256(x.astype("<f4").tobytes()).hexdigest() for x in streams],
                chunk_schedule=schedule)
        rows[i] = dict(split=r["split"], audio_sha256=sha256_file(mix), publisher_input_sha256=sha256_file(raw),
                       publisher_output_sha256=[sha256_file(x) for x in outputs], samples=len(wave),
                       source_match=measures, predictions=predictions)
        print(i, {k:v["agreement"]["mean_abs_pearson"] for k,v in predictions.items()}, flush=True)
    result = dict(milestone_sha256=sha256_file(args.milestone), checkpoints={previous["updates"]:previous["checkpoint_sha256"],
        proof["updates"]:proof["checkpoint_sha256"]}, mixtures=rows,
        scope=f"Two local frozen checkpoints on all ten published {args.size.title()} examples. Magnitude of zero-mean correlation after optimal two-stream assignment is agreement with publisher predictions. No clean reference or corpus WER used.")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
