"""Two-stage supervised spatial encoder training on provenance-labelled, prebatched snippets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'vendor/phasecoder'))
from phasecoder_jax import model_hparams, phasecoder_model, utils

STAGES = {"clean": (670_000, 1e-4, 1e-5, 1_500_000),
          "distractors": (30_000, 1e-5, 9e-6, 30_000)}


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest(path, stage):
    manifest = json.loads(path.read_text())
    if manifest["stage"] != stage or not manifest["label_provenance"].strip():
        raise ValueError("Expected the selected stage and documented coordinate-to-class convention")
    splits = {}
    for split in ("train", "dev"):
        rows = manifest[split]
        if not rows or any(not row["leakage_groups"] for row in rows):
            raise ValueError(f"Missing {split} batches or room/speaker groups")
        for row in rows:
            row["file"] = (path.parent / row["file"]).resolve()
            if checksum(row["file"]) != row["sha256"]:
                raise ValueError(f"Batch fingerprint changed: {row['file']}")
        splits[split] = rows
    for field in ("sha256", "leakage_groups"):
        groups = [{item for row in rows for item in
                  (row[field] if field == "leakage_groups" else [row[field]])} for rows in splits.values()]
        if groups[0] & groups[1]:
            raise ValueError("Train/dev share " + field)
    return splits


def distractor_mix(clean, distractor, labels, no_source, rng):
    if clean.shape != distractor.shape or not np.isfinite(distractor).all():
        raise ValueError("Expected an aligned multichannel distractor")
    if no_source.shape != (3,) or no_source.dtype.kind not in "iu" or (no_source < 0).any() or (no_source >= [38,18,13]).any():
        raise ValueError("Missing verified no-source class indices")
    size = len(clean)
    snr = rng.uniform(-5, 15, size=(size,1,1))
    def rms(x):
        return np.sqrt(np.mean(np.square(x.astype(np.float64)), axis=(1,2), keepdims=True))
    signal, noise = rms(clean), rms(distractor)
    if (signal <= 0).any() or (noise <= 0).any():
        raise ValueError("The augmentation input needs active clean sources and distractors before dropout")
    scaling = signal / (noise * np.power(10.0, snr / 20.0))
    keep_source = rng.random((size,1,1)) >= .05
    keep_noise = rng.random((size,1,1)) >= .05
    wave = clean * keep_source + distractor * scaling * keep_noise
    return wave.astype(np.float32), np.where(keep_source[:,0], labels, no_source)


def batch(row, size, stage, rng):
    with np.load(row["file"], allow_pickle=False) as data:
        wave, positions, labels = (data[k] for k in ("wave", "positions_m", "labels"))
        if wave.ndim != 3 or wave.shape[:2] != (size, 4000) or not 3 <= wave.shape[2] <= 8:
            raise ValueError("Expected [batch,4000,3..8] 16 kHz waveforms")
        if int(data["sample_rate"]) != 16000 or positions.shape != (size, wave.shape[-1], 3):
            raise ValueError("Sample rate or ordered microphone coordinates mismatch")
        if labels.dtype.kind not in "iu" or labels.shape != (size, 3) or (labels < 0).any() or (labels >= [38,18,13]).any():
            raise ValueError("Expected integer azimuth/elevation/distance head indices")
        if not np.isfinite(wave).all() or not np.isfinite(positions).all():
            raise ValueError("Nonfinite input")
        if "distractor_wave" in data:
            if stage != "distractors":
                raise ValueError("Clean stage received distractors")
            wave, labels = distractor_mix(wave, data["distractor_wave"], labels, data["no_source_labels"], rng)
        mpe = np.asarray([phasecoder_model.arbitrary_mic_geometry_embeddings(p) for p in positions])
        if not np.isfinite(mpe).all():
            raise ValueError("Undefined geometry under the official microphone embedding")
        return jnp.asarray(wave, jnp.float32), jnp.asarray(mpe, jnp.float32), jnp.asarray(labels, jnp.int32)


def objective(model, wave, mpe, labels):
    features = utils.get_mag_phase_features(wave)
    embedding = model(features, mpe, train=True)[3]
    heads = (model.dense_azimuth, model.dense_elevation, model.dense_dist)
    losses = [optax.softmax_cross_entropy_with_integer_labels(head(embedding), labels[:, i]).mean()
              for i, head in enumerate(heads)]
    return losses[0] + losses[1] + 0.5 * losses[2]


@nnx.jit
def update(model, optimizer, wave, mpe, labels):
    loss, grads = nnx.value_and_grad(objective)(model, wave, mpe, labels)
    optimizer.update(model, grads)
    return loss


score = nnx.jit(objective)


def variables(objects):
    for prefix, obj in objects.items():
        for key, var in nnx.to_flat_state(nnx.state(obj)):
            yield prefix + "/" + "/".join(map(str, key)), var


def write_state(path, objects, metadata):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        name = out.name
        try:
            np.savez(out, metadata=json.dumps(metadata), **{k: np.asarray(v[...]) for k,v in variables(objects)})
            out.flush()
            os.fsync(out.fileno())
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)


def restore(path, objects):
    with np.load(path, allow_pickle=False) as data:
        for key, var in variables(objects):
            arr = data[key]
            if arr.shape != var.shape:
                raise ValueError(key)
            var[...] = jnp.asarray(arr)
        return json.loads(str(data["metadata"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--parent", type=Path, help="Clean-stage checkpoint for stage two")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--weight-decay", type=float, required=True, help="Author decay coefficient unavailable")
    p.add_argument("--max-steps", type=int, help="Optional declared partial run")
    p.add_argument("--save-every", type=int, default=1000)
    a = p.parse_args()
    steps, peak, end, horizon = STAGES[a.stage]
    limit = steps if a.max_steps is None else a.max_steps
    if not 0 < limit <= steps or a.save_every < 1 or a.batch_size < 1 or a.weight_decay < 0:
        p.error("Invalid optimizer, batch size or step budget")
    if (a.stage == "distractors") != bool(a.parent) or (a.parent and a.parent.resolve()==a.output.resolve()):
        p.error("Stage two needs a separate clean-stage parent")
    rows = read_manifest(a.manifest, a.stage)
    model = phasecoder_model.PhasecoderModel(nnx.Rngs(params=a.seed), model_hparams.HParams())
    schedule = optax.warmup_cosine_decay_schedule(0, peak, 2000, horizon, end)
    optimizer = nnx.Optimizer(model, optax.adamw(schedule, weight_decay=a.weight_decay), wrt=nnx.Param)
    objects = {"net": model, "optimizer": optimizer}
    groups = {s: sorted({g for row in rs for g in row["leakage_groups"]}) for s,rs in rows.items()}
    batches = {s: sorted({row["sha256"] for row in rs}) for s,rs in rows.items()}
    protocol = dict(stage=a.stage, seed=a.seed, batch_size=a.batch_size, weight_decay=a.weight_decay,
                    manifest_sha256=checksum(a.manifest), groups=groups, batches=batches,
                    parent_sha256=checksum(a.parent) if a.parent else None)
    if a.parent:
        parent = restore(a.parent, {"net": model})
        if parent["protocol"]["stage"] != "clean":
            raise ValueError("Expected clean-stage weights")
        for field, values in (("groups",groups), ("batches",batches)):
            if any(set(parent["protocol"][field][s]) & set(values[t]) for s,t in (("train","dev"),("dev","train"))):
                raise ValueError("Stage two crosses clean-stage Train/Dev assignments")
    start = 0
    if a.output.exists():
        previous = restore(a.output, objects)
        if previous["protocol"] != protocol or previous["step"] > limit:
            raise ValueError("Existing checkpoint belongs to another run or later step")
        start = previous["step"]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    for step in range(start, limit):
        rng = np.random.default_rng([a.seed, step])
        row = rows["train"][int(rng.integers(len(rows["train"])))]
        loss = float(update(model, optimizer, *batch(row, a.batch_size, a.stage, rng)))
        if not np.isfinite(loss):
            raise FloatingPointError(step)
        if (step+1) % a.save_every == 0 or step+1 == limit:
            dev = float(np.mean([float(score(model, *batch(r, a.batch_size, a.stage, np.random.default_rng([a.seed,i,1])))) for i,r in enumerate(rows["dev"])]))
            if not np.isfinite(dev):
                raise FloatingPointError("Nonfinite validation loss")
            receipt = dict(protocol=protocol, step=step+1, train_loss=loss, dev_loss=dev)
            write_state(a.output, objects, receipt)
            print(json.dumps({k:v for k,v in receipt.items() if k!="protocol"}), flush=True)


if __name__ == "__main__":
    main()
