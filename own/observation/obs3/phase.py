"""Multi-source readout fitted on disjoint speakers over frozen PhaseCoder embeddings."""

import argparse
import itertools
import sys
import numpy as np
from controls import ANGLES, SIRS, MICS, stems, mix, seats
from spatial import match, report, similarity, write
from language import RESULTS, rows
from manifest import OWN, HERE

CACHE = HERE / "assets/phase_features"
GRID = np.arange(0, 360, 5)
CONDITIONS = list(itertools.product(ANGLES, SIRS))


def encode():
    sys.path.insert(0, str(OWN / "baseline/.artifacts/src/phasecoder"))
    from phasecoder_jax import checkpoint_utils, phasecoder_model, utils

    model = checkpoint_utils.load_model()
    geometry = phasecoder_model.arbitrary_mic_geometry_embeddings(MICS)
    geometry[0] = 0.0  # At the centroid the published radial amplitude is exactly zero.
    assert np.isfinite(geometry).all()
    CACHE.mkdir(exist_ok=True)

    def feature(wavs):
        frames = np.stack(wavs).reshape(-1, 4000, 7)
        chunks = []
        az = []
        for start in range(0, len(frames), 16):
            batch = frames[start : start + 16]
            padded = np.pad(batch, [(0, 16 - len(batch)), (0, 0), (0, 0)])
            output = checkpoint_utils.eval_step(model, utils.get_mag_phase_features(padded), geometry)
            chunks.append(np.asarray(output[-1])[: len(batch)])
            az.append(np.asarray(output[0])[: len(batch)])
        return [np.concatenate(x).reshape(len(wavs), 8, -1).mean(1) for x in (chunks, az)]

    for row in rows("pairs"):
        path = CACHE / (row["pair"] + ".npz")
        if path.exists():
            continue
        data = stems(row)
        waves = [mix(data, a, s)[0] for a, s in CONDITIONS]
        waves.extend([data["strong"], data["30"]])
        emb, az = feature(waves)
        assert np.isfinite(emb).all() and emb.shape == (32, 256)
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, emb=emb, az=az)
        path.with_suffix(".tmp").replace(path)


def fit(cache=CACHE, model_name="PhaseCoder + head", prefix="phase"):
    import torch
    from torch import nn

    torch.manual_seed(421)
    torch.set_num_threads(2)
    X = {}
    Y = {}
    for row in rows("pairs"):
        split = row["split"]
        e = np.load(cache / (row["pair"] + ".npz"))["emb"]
        directions = [[row["ref_deg"], row["ref_deg"] + row["sign"] * a] for a, s in CONDITIONS] + [
            [row["ref_deg"]],
            [row["ref_deg"] + row["sign"] * 30],
        ]
        targets = np.array(
            [
                np.maximum.reduce([np.exp(-0.5 * ((((GRID - v + 180) % 360) - 180) / 5) ** 2) for v in vs])
                for vs in directions
            ]
        )
        X.setdefault(split, []).append(e)
        Y.setdefault(split, []).append(targets)
    x = {s: torch.tensor(np.concatenate(v)).float() for s, v in X.items()}
    y = {s: torch.tensor(np.concatenate(v)).float() for s, v in Y.items()}
    mu = x["train"].mean(0)
    sd = x["train"].std(0).clamp_min(1e-4)
    x = {s: (v - mu) / sd for s, v in x.items()}
    head = nn.Sequential(
        nn.Linear(x["train"].shape[1], 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, len(GRID))
    )
    optim = torch.optim.AdamW(head.parameters(), lr=0.001)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0))
    best = float("inf")
    for epoch in range(45):
        head.train()
        for ix in torch.randperm(len(x["train"])).split(128):
            optim.zero_grad()
            value = loss(head(x["train"][ix]), y["train"][ix])
            value.backward()
            optim.step()
        head.eval()
        with torch.no_grad():
            val = float(loss(head(x["dev"]), y["dev"]))
        if val < best:
            best = val
            torch.save(
                dict(weights=head.state_dict(), mu=mu, sd=sd, epoch=epoch, dev_loss=best),
                RESULTS / (prefix + "-head.pt"),
            )
    head.load_state_dict(torch.load(RESULTS / (prefix + "-head.pt"), weights_only=True)["weights"])
    head.eval()
    # The real-array JAX and PyTorch runners share this NumPy representation.
    np.savez(
        RESULTS / (prefix + "-head.npz"),
        mu=mu.numpy(),
        sd=sd.numpy(),
        **{key: value.numpy() for key, value in head.state_dict().items()},
    )
    from spatial import peak_pair

    output = []
    singles = []
    for row in rows("pairs"):
        if row["split"] == "train":
            continue
        with np.load(cache / (row["pair"] + ".npz")) as z:
            with torch.no_grad():
                logits = head((torch.tensor(z["emb"]) - mu) / sd).numpy()
            native = z["az"][-2:] if "az" in z else None
        for i, (a, sir) in enumerate(CONDITIONS):
            pos = seats(row, a)
            rho = similarity(pos[row["weak"]], pos[row["strong"]])
            az = GRID[peak_pair(logits[i])]
            output.append(report(model_name, row, a, sir, match(az, pos), **rho, directions=az.tolist()))
        for idx, s in enumerate(["strong", "weak"] if native is not None else []):
            singles.append(
                dict(
                    pair=row["pair"],
                    source=s,
                    split=row["split"],
                    truth=seats(row, 30)[row[s]],
                    native_argmax=int(native[idx].argmax()),
                    native_probs=native[idx].tolist(),
                )
            )
    write(RESULTS / ("spatial-" + prefix + ".jsonl"), output)
    if singles:
        write(RESULTS / (prefix + "-native-single.jsonl"), singles)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["encode", "fit"])
    a = ap.parse_args()
    encode() if a.stage == "encode" else fit()
