"""Persist pre-decoder vectors and decisions separately. Never read labels in inference."""

import os
import csv
import hashlib
import json
from collections import defaultdict

import numpy as np
import torch


class Capture:
    def __init__(self, directory, dataset, path, xyz, count, start, paced):
        self.directory = directory
        self.path = path
        self.meta = dict(
            dataset=dataset,
            input=str(path),
            xyz_m=xyz.tolist(),
            chunks=count,
            start_s=start,
            chunk_s=0.24,
            paced=paced,
            spatial="PhaseCoder dense_2 ReLU, original MPE, no GCC",
            acoustic="block 15 last 3 tokens, trailing input, cache off",
            context="Nemotron streaming, continuous, direct 8-slot sigmoid",
            protocol="three_models_v3",
            torch=torch.__version__,
            device=torch.cuda.get_device_name(),
        )
        self.vectors = defaultdict(list)

    def add(self, name, output):
        # Pool only the current 240 ms for the common representation probe.
        vec = output[0] if name == "spatial" else output[0][-3:].mean(0)
        self.vectors[name].append(vec.clone())
        if name != "spatial":
            self.vectors[name + "_slots"].append(output[1].clone())

    def save(self, transcripts, activities, rttm):
        dst = self.directory
        with (dst / "words.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["emit_grid_s", "word", *transcripts])
            for group in zip(*(tr.words for tr in transcripts.values()), strict=True):
                t, _, word = group[0]
                if word.strip():
                    assert all(row[0] == t and row[2] == word for row in group)
                    writer.writerow([round(t, 2), word, *(row[1] for row in group)])
        arrays = {k: torch.stack(v).cpu().numpy() for k, v in self.vectors.items()}
        self.meta["tensor_sha256"] = {
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()
        }
        if os.getenv("ARRAY8_SAVE_FEATURES") == "1":
            np.savez_compressed(dst / "representations.npz", **arrays)
        np.savez_compressed(
            dst / "activity.npz", **{k: v[0] for k, v in activities.items()}
        )
        with self.path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        self.meta.update(
            sha256=digest,
            reference=str(rttm) if rttm else None,
        )
        (dst / "run.json").write_text(json.dumps(self.meta, indent=2) + "\n")
