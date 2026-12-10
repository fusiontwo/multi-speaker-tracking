"""Apply learned spatial direction heads to enrollment/target recordings and the UMA-16 replay."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.special import expit
from controls import MICS
from language import records, rows, RESULTS
from manifest import HERE, OWN
from spatial import write


def geometry(uma=False):
    if not uma:
        return MICS
    xy = 0.021 * np.array(
        [
            [1, -3],
            [3, -3],
            [1, -1],
            [3, -1],
            [1, 1],
            [3, 1],
            [1, 3],
            [3, 3],
            [-3, 3],
            [-1, 3],
            [-3, 1],
            [-1, 1],
            [-3, -1],
            [-1, -1],
            [-3, -3],
            [-1, -3],
        ]
    )
    return np.column_stack((xy, np.zeros(16)))


def readout_weights(prefix):
    return np.load(RESULTS / (prefix + "-head.npz"))


class Head:
    def __init__(self, model, coords):
        self.model = model
        self.w = readout_weights("phase" if model == "phase" else "neural-adapted")
        if model == "phase":
            sys.path.insert(0, str(OWN / "baseline/.artifacts/src/phasecoder"))
            from phasecoder_jax import checkpoint_utils, phasecoder_model, utils

            self.net = checkpoint_utils.load_model()
            self.mpe = phasecoder_model.arbitrary_mic_geometry_embeddings(coords)
            self.mpe[np.linalg.norm(coords - coords.mean(0), axis=1) < 1e-10] = 0.0
            self.step = checkpoint_utils.eval_step
            self.features = utils.get_mag_phase_features
        else:
            import torch
            from spatial import Neural

            self.net = Neural("cuda")
            from datasets.mic_pos_utils import get_all_pairs, prepare_mic_pos

            ix = get_all_pairs(len(coords), device="cuda")
            self.net.i, self.net.j = ix.T
            self.net.pos = prepare_mic_pos(
                torch.tensor(coords[None], device="cuda", dtype=torch.float32), ix[None]
            )
            self.capture = []

            def hook(module, inputs):
                self.capture[:] = [inputs[0].detach().mean(1).cpu().numpy()[0]]

            self.net.net.fnn_doa.register_forward_pre_hook(hook)

    def features_phase(self, x):
        # Fixed 250 ms native windows. Weight the zero-padded tail by its observed length.
        n = len(x)
        nwin = (n + 3999) // 4000
        parts = np.pad(x, ((0, nwin * 4000 - n), (0, 0))).reshape(nwin, 4000, -1)
        out = []
        for i in range(0, nwin, 16):
            w = parts[i : i + 16]
            batch = np.pad(w, ((0, 16 - len(w)), (0, 0), (0, 0)))
            emb = self.step(self.net, self.features(batch), self.mpe)[-1]
            out.extend(np.asarray(emb)[: len(w)])
        weights = np.minimum(4000, n - np.arange(nwin) * 4000)
        return np.average(out, axis=0, weights=weights)

    def __call__(self, x):
        if self.model == "phase":
            e = self.features_phase(x)
        else:
            x = np.pad(x, ((0, max(0, 2000 - len(x))), (0, 0)))
            self.net.forward([x])
            e = self.capture[0]
        w = self.w
        z = (e - w["mu"]) / w["sd"]
        return expit(np.maximum(z @ w["0.weight"].T + w["0.bias"], 0) @ w["3.weight"].T + w["3.bias"])


def enrolled_scores(spec, enrolled):
    # Distribute each candidate's enrollment mass over direction bins; raw audio embeddings never score identities.
    return {key: float(spec @ val / np.maximum(val.sum(), 1e-10)) for key, val in enrolled.items()}


def meetings(head, model):
    en = rows("enrollment")
    ta = rows("targets")
    for m, rec in records().items():
        if rec["role"] not in ("dev", "test"):
            continue
        x = np.stack([sf.read(path, dtype="float32")[0] for path in rec["channels"]], axis=1)
        enrollment = defaultdict(list)
        for e in en:
            if e["meeting"] == m:
                enrollment[e["speaker"]].append(head(x[e["lo"] : e["hi"]]))
        prof = {s: np.mean(v, axis=0) for s, v in enrollment.items()}
        for t in ta:
            if t["meeting"] != m:
                continue
            scores = enrolled_scores(head(x[t["lo"] : t["hi"]]), prof)
            yield dict(
                uid=t["uid"],
                meeting=m,
                split=rec["role"],
                model=model,
                pred=max(scores, key=scores.get),
                scores=scores,
            )


def measured(head):
    import csv

    base = HERE.parent / "obs1"
    ep = Path(json.loads((HERE.parent / "obs2/config.json").read_text())["episode"])
    channels = [
        wavfile.read(ep / "unzipped_16channel" / f"A1-mic-{i:02d}.wav", mmap=True)[1] for i in range(1, 17)
    ]

    def read(a, b):
        return np.stack([c[a:b] for c in channels], axis=1).astype("float32") / np.float32(2**31)

    # Register from independent seat sweeps; use the same windows as obs1 (222 ms).
    slots = json.loads((ep / "qc.json").read_text())["slots"]
    en = {int(t["slot"][1:]): head(read(t["start"]["frame"], t["start"]["frame"] + 8000)) for t in slots}
    for r in csv.DictReader((base / "pair_windows.csv").open()):
        end = int(r["end_frame"])
        scores = enrolled_scores(head(read(end - 3680, end - 128)), en)
        pred = sorted(scores, key=scores.get, reverse=True)[:2]
        truth = {int(r["seat_a"]), int(r["seat_b"])}
        yield dict(
            end_frame=end,
            pair="+".join(str(s) for s in sorted(truth)),
            exact=int(set(pred) == truth),
            level_gap_db=float(r["level_gap_db"]),
            pred=pred,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["phase", "neural"])
    ap.add_argument("--meetings-only", action="store_true")
    a = ap.parse_args()
    model = "PhaseCoder + head" if a.model == "phase" else "Neural-SRP + head"
    head = Head(a.model, geometry())
    write(RESULTS / f"spatial-{a.model}-adapt-meeting.jsonl", meetings(head, model))
    if not a.meetings_only:
        head = Head(a.model, geometry(True))
        write(RESULTS / f"uma-{a.model}.jsonl", measured(head))
