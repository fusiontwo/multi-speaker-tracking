"""Evaluate the public PhaseCoder checkpoint on the official RSL2019 test WAVs without historical run artifacts."""

import argparse
import base64
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


RELEASE = "7db2e47c4653041d5a526236f6f61e44debf3efa"
CHECKPOINT = "53c4e4fa4618c54f8e656d82b8ab6d3543d04d5429788932a9c9ada776b5f707"
RSL_TEST = "3f6a6a05fa32ca62b89dbf5aa83340697dbdd1c4a9d3aedc55d48451ef9a75ae"


def rsl_wave_bytes(path):
    if path.is_file():
        return path.read_bytes()
    meta = json.loads(path.with_suffix(".riff.json").read_bytes())
    samples = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            path.with_suffix(".flac"),
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    return base64.b64decode(meta["prefix"]) + samples + base64.b64decode(meta["suffix"])


def digest_roster(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def load_release(repo, work):
    repo = repo.resolve()
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if head != RELEASE:
        raise ValueError(f"Expected PhaseCoder revision {RELEASE}, found {head}")
    subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", "phasecoder_jax"], check=True)
    sys.path.insert(0, str(repo))
    from flax import nnx
    import orbax.checkpoint as ocp
    from phasecoder_jax import checkpoint_utils, model_hparams, phasecoder_model

    source = repo / "checkpoints/v1"
    hashes = {
        str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source.rglob("*")
        if p.is_file() and p.name != "_METADATA"
    }
    if digest_roster(hashes) != CHECKPOINT:
        raise ValueError("Released checkpoint files do not match the pinned v1 bytes.")
    hp = model_hparams.HParams()
    shape_model = phasecoder_model.PhasecoderModel(rngs=nnx.Rngs(params=0), hparams=hp)
    _, shape_state = nnx.split(shape_model)
    # v1 omits Orbax tree metadata. Only this schema file is taken from the shape-compatible save.
    with ocp.StandardCheckpointer() as writer:
        writer.save(str(work / "schema"), shape_state)
        writer.wait_until_finished()
    overlay = work / "checkpoint"
    overlay.mkdir()
    for p in source.iterdir():
        if p.name != "_METADATA":
            (overlay / p.name).symlink_to(p.resolve(), target_is_directory=p.is_dir())
    shutil.copyfile(work / "schema/_METADATA", overlay / "_METADATA")
    return checkpoint_utils.load_model(checkpoint_path=overlay, hparams=hp), hp


def predict_directions(model, hp, windows, coords, *, phase_transform=None):
    import jax.numpy as jnp
    from phasecoder_jax import checkpoint_utils, phasecoder_model, utils

    emb = phasecoder_model.arbitrary_mic_geometry_embeddings(
        coords, embedding_dim=hp.transformer_embed_dim
    )
    outputs = []
    for start in range(0, len(windows), 32):
        part = windows[start : start + 32]
        batch = np.pad(part, ((0, 32 - len(part)), (0, 0), (0, 0)))
        features = utils.get_mag_phase_features(jnp.asarray(batch), hparams=hp)
        if phase_transform is not None:
            positions = jnp.broadcast_to(coords, (len(batch), *coords.shape))
            features = phase_transform(features, positions)
        pred = np.asarray(checkpoint_utils.eval_step(model, features, emb)[0])[: len(part)]
        assert pred.shape == (len(part), 38) and np.isfinite(pred).all()
        outputs.append(pred)
    return np.concatenate(outputs)


def evaluate(args):
    if args.webrtc_path:
        sys.path.insert(0, str(args.webrtc_path.resolve()))
    import jax
    import webrtcvad

    paths = set(args.audio_dir.glob("test_*.wav"))
    paths.update(p.with_suffix("").with_suffix(".wav") for p in args.audio_dir.glob("test_*.riff.json"))
    if len(paths) != 80:
        raise ValueError(f"Expected 80 RSL2019 test recordings in {args.audio_dir}; found {len(paths)}")
    coords = 0.032 / np.sqrt(2.0) * np.array([[-1, 1, 0], [-1, -1, 0], [1, -1, 0], [1, 1, 0]])
    hashes = {}
    records = {}
    with tempfile.TemporaryDirectory() as tmp:
        model, hp = load_release(args.release, Path(tmp))
        for i, p in enumerate(sorted(paths)):
            match = re.fullmatch(r"test_(100|150)_(\d+)_t[1-4]\.wav", p.name)
            if not match:
                raise ValueError(f"Unrecognized RSL filename {p.name}")
            data = rsl_wave_bytes(p)
            hashes[p.name] = hashlib.sha256(data).hexdigest()
            sr, pcm = wavfile.read(io.BytesIO(data))
            assert sr == 48000 and pcm.dtype == np.int16 and pcm.shape[1] == 6
            wave = resample_poly(pcm[:, 1:5].astype(np.float32) / 32768, 1, 3, axis=0)
            n = len(wave) // 4000
            windows = wave[: 4000 * n].reshape(n, 4000, 4)
            labels = predict_directions(model, hp, windows, coords).argmax(axis=1)
            vad = webrtcvad.Vad(0)
            packets = pcm[: 12000 * n, 1].reshape(n * 25, 480)
            active = (
                np.array([vad.is_speech(b.astype("<i2").tobytes(), 48000) for b in packets])
                .reshape(n, 25)
                .sum(axis=1)
                >= 17
            )
            err = np.abs((-180 + 10 * labels - int(match[2]) + 180) % 360 - 180)
            record = {
                "audio_sha256": hashes[p.name],
                "frames": n,
                "webRTC_speech_frames": int(active.sum()),
                "prediction_classes_sha256": hashlib.sha256(
                    labels.astype("uint8").tobytes()
                ).hexdigest(),
            }
            for name, mask in [("model", labels != 37), ("webRTC_and_model", active & (labels != 37))]:
                e = err[mask]
                record[name] = dict(
                    frames=len(e), absolute_error_degrees=int(e.sum()), hits=int((e <= 10).sum())
                )
            records[p.name] = record
            if (i + 1) % 10 == 0:
                print(f"RSL test {(i + 1)}/80", flush=True)
    if digest_roster(hashes) != RSL_TEST:
        raise ValueError("The 80 WAV files differ from the official Zenodo RSL2019 test set.")
    summary = {}
    for name in ("model", "webRTC_and_model"):
        scored = [r[name] for r in records.values() if r[name]["frames"]]
        summary[name] = dict(
            recordings=len(scored),
            scored_frames=sum(r["frames"] for r in scored),
            macro_mae=float(np.mean([r["absolute_error_degrees"] / r["frames"] for r in scored])),
            macro_acc10=float(100 * np.mean([r["hits"] / r["frames"] for r in scored])),
        )
    return dict(
        source_revision=RELEASE,
        checkpoint_roster_sha256=CHECKPOINT,
        input_roster_sha256=RSL_TEST,
        platform=jax.default_backend(),
        versions={
            v: importlib.metadata.version(v)
            for v in ("jax", "jaxlib", "flax", "orbax-checkpoint", "numpy", "scipy", "webrtcvad-wheels")
        },
        scope="Signed 10-degree grid, 38-way argmax, original array order, raw PCM at unit scale, independent 250 ms windows, recording macro, inclusive 10 degrees.",
        summary=summary,
        recordings=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", type=Path, required=True, help="pinned public PhaseCoder Git checkout"
    )
    parser.add_argument(
        "--audio-dir", type=Path, required=True, help="RSL2019/test_data from Zenodo 4925958"
    )
    parser.add_argument(
        "--webrtc-path", type=Path, help="optional external webrtcvad-wheels installation"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(args.output)
