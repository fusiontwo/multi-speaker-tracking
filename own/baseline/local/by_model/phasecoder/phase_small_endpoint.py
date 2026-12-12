"""Run a frozen independently trained Small checkpoint on all available paper datasets."""

import argparse
import hashlib
import fcntl
import io
import json
from math import gcd
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_replay as replay  # noqa: E402
from phase_decode import decode  # noqa: E402
from phase_failure import HERE  # noqa: E402
from phase_rsl_public import predict_directions  # noqa: E402
import phasecoder_1p5m_retrain_20261202 as train  # noqa: E402


def test_recordings(rows):
    for row in rows:
        raw = replay.rsl_wave_bytes(replay.evaluation.RSL_TEST_META / Path(row["member"]).name)
        assert hashlib.sha256(raw).hexdigest() == row["raw_sha256"]
        sr, pcm = wavfile.read(io.BytesIO(raw))
        assert sr == 48000 and pcm.dtype == np.int16 and pcm.shape[1] == 6
        wave = resample_poly(pcm[:, 1:5].astype(np.float32) / 32768, 1, 3, axis=0)
        assert len(wave) // 4000 == row["frames"]
        yield wave[: row["frames"] * 4000].reshape(-1, 4000, 4)


def direction_predictor(coords, microphone_frame, spatial_predict=None):
    if spatial_predict is not None:
        return lambda model, hp, wave: spatial_predict(wave, coords), 0.0
    if not microphone_frame:
        return lambda model, hp, wave: predict_directions(model, hp, wave, coords), 0.0
    from phase_channel_recovery import microphone_frame as transform

    channels = np.arange(len(coords), dtype=float)[None, None, :]
    order, xyz, offset = transform(channels, coords[None], True)
    indices = order[0, 0].astype(int)
    return lambda model, hp, wave: predict_directions(model, hp, wave[:, :, indices], xyz[0]), float(
        offset[0]
    )


def dev_archive(archive, rows, verification):
    """Read the verified recordings once, preserving manifest order independently of TAR order."""
    with archive.open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == replay.evaluation.RSL_SHA
    probes = {}
    if verification:
        receipt = json.loads(verification.read_bytes())
        assert receipt["archive_sha256"] == replay.evaluation.RSL_SHA
        probes = {int(k): v for k, v in receipt["samples_sha256"].items()}
    offsets = np.cumsum([0] + [row["frames"] for row in rows])
    pending = {row["member"]: (row, off) for row, off in zip(rows, offsets[:-1], strict=True)}
    assert len(pending) == len(rows)
    data, indices, count = [], [], 0
    with tarfile.open(archive, mode="r|gz") as source:
        for member in source:
            if member.name not in pending:
                continue
            row, offset = pending.pop(member.name)
            raw = source.extractfile(member).read()
            assert hashlib.sha256(raw).hexdigest() == row["raw_sha256"]
            rate, pcm = wavfile.read(io.BytesIO(raw))
            assert rate == row["sample_rate"] and pcm.dtype == np.int16
            channels = [0, 1, 2, 3] if pcm.shape[1] == 4 else [1, 2, 3, 4]
            factor = gcd(rate, 16000)
            w = resample_poly(
                pcm[:, channels].astype("f4") / 32768, 16000 // factor, rate // factor, axis=0
            )
            n = row["frames"]
            assert len(w) // 4000 == n
            frames = w[: n * 4000].reshape(n, 4000, 4)
            for index in [i for i in probes if offset <= i < offset + n]:
                assert hashlib.sha256(frames[index - offset].tobytes()).hexdigest() == probes.pop(index)
            data.append(frames)
            indices.append(np.arange(offset, offset + n))
            count += n
            if count >= 512:
                yield np.concatenate(indices), np.concatenate(data)
                data, indices, count = [], [], 0
    assert not pending and not probes
    if count:
        yield np.concatenate(indices), np.concatenate(data)


def rsl(
    model,
    hp,
    split,
    cache,
    sha,
    output=HERE,
    microphone_frame=False,
    spatial_predict=None,
    archive=None,
    verification=None,
    other=None,
):
    root = replay.ARCHIVE / "rsl"
    rows = json.loads((root / f"rsl-{split}.json").read_bytes())["recordings"]
    coords = np.array(
        json.loads((root / "array-geometry.json").read_bytes())["meters"], dtype=np.float32
    )
    total = sum(row["frames"] for row in rows)
    if split == "test":
        pieces = test_recordings(rows)
    elif archive is None:
        receipt = json.loads((cache / "complete.json").read_bytes())
        assert (
            receipt["archive_sha256"] == replay.evaluation.RSL_SHA and receipt["frames"]["dev"] == total
        )
        waves = np.load(cache / "dev.npy", mmap_mode="r")
        assert waves.shape == (total, 4000, 4)
        pieces = (waves[i : i + 1024] for i in range(0, total, 1024))
    infer, offset = direction_predictor(coords, microphone_frame, spatial_predict)

    targets = [(model, hp, sha, output)]
    if other is not None:
        targets.append(other)
    predictions = [np.full((total, 2), 255, dtype=np.uint8) for _ in targets]
    if split == "dev" and archive:
        indexed = dev_archive(archive, rows, verification)
    else:
        def ordered():
            offset = 0
            for frames in pieces:
                yield slice(offset, offset + len(frames)), frames
                offset += len(frames)
            assert offset == total
        indexed = ordered()
    for indices, frames in indexed:
        for (network, params, _, _), classes in zip(targets, predictions, strict=True):
            post = infer(network, params, frames)
            classes[indices] = np.stack([post[:, :37].argmax(1), post.argmax(1)], axis=1)
    metadata = {"direction_offset_deg": offset} if microphone_frame else {}
    for (_, _, identity, directory), classes in zip(targets, predictions, strict=True):
        assert classes[:, 0].max() <= 36 and classes[:, 1].max() <= 37
        np.savez_compressed(
            directory / f"small-{split}-classes.npz", classes=classes, checkpoint_sha256=identity, **metadata
        )
    print(split, len(rows), total, flush=True)


def locata(model, hp, sha, output=HERE, microphone_frame=False, spatial_predict=None):
    manifest = json.loads((replay.ARCHIVE / "locata/recordings.json").read_bytes())["recordings"]
    records = {}
    for row in manifest:
        name = row["recording"]
        if name.split("/")[1] not in ("task1", "task2"):
            continue
        wave, truth, vad, xyz, meta = replay.evaluation.rs.load_recording(
            replay.evaluation.locata_source(name), name
        )
        assert meta["files_sha256"] == row["files_sha256"]
        n = len(truth)
        infer, offset = direction_predictor(xyz, microphone_frame, spatial_predict)
        post = infer(model, hp, wave[: n * 4000].reshape(n, 4000, 8))
        active = vad >= 2 / 3
        quiet = (vad == 0).all(axis=1)
        decoded = decode(post, active.sum(1))
        oracle_errors = []
        emitted_errors = []
        for i, pred in enumerate(decoded):
            t = truth[i, active[i]]
            if not len(t) or not np.isfinite(t).all():
                continue
            distances = np.abs((np.asarray(pred)[:, None] + offset - t + 180) % 360 - 180)
            a, b = linear_sum_assignment(distances)
            oracle_errors.append(float(distances[a, b].mean()))
            if post[i].argmax() != 37:
                angle = post[i].argmax() * 10 - 180 + offset
                emitted_errors.append(float(np.abs((angle - t + 180) % 360 - 180).min()))
        records[name] = dict(
            active=len(oracle_errors),
            emitted=len(emitted_errors),
            quiet=int(quiet.sum()),
            emitted_quiet=int(np.count_nonzero(post[quiet].argmax(axis=1) != 37)),
            oracle_frame_errors=oracle_errors,
            native_emitted_errors=emitted_errors,
        )
    assert len(records) == 31 and sum(r["active"] for r in records.values()) == 522

    def metrics(errors):
        return [float(np.mean(errors)), float(100 * np.mean(np.asarray(errors) <= 10))]

    splits = {
        s: np.mean(
            [
                metrics(r["oracle_frame_errors"])
                for k, r in records.items()
                if k.startswith(s + "/") and r["active"]
            ],
            axis=0,
        ).tolist()
        for s in ("dev", "eval")
    }
    emitted = [v for r in records.values() for v in r["native_emitted_errors"]]
    all_errors = [v for r in records.values() for v in r["oracle_frame_errors"]]
    report = dict(
        checkpoint_sha256=sha,
        splits=splits,
        equal_split_macro=np.mean(list(splits.values()), axis=0).tolist(),
        oracle_pooled=metrics(all_errors),
        native_frames=len(emitted),
        quiet_frames=sum(r["quiet"] for r in records.values()),
        native_false_active_quiet=sum(r["emitted_quiet"] for r in records.values()),
        native_coverage=100 * len(emitted) / 522,
        native_conditional=metrics(emitted) if emitted else None,
        native_all_acc10=100 * sum(v <= 10 for v in emitted) / 522,
        recordings=records,
    )
    (output / "small-locata.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("locata", report["equal_split_macro"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("part", choices=["dev", "test", "locata"], nargs="+")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--cache", type=Path)
    source.add_argument(
        "--archive", type=Path, help="Stream RSL Dev directly from the pinned original TAR."
    )
    p.add_argument(
        "--dev-probes", type=Path, help="Cross-check windows against an earlier verified cache."
    )
    p.add_argument("--output", type=Path, default=HERE)
    variants = p.add_mutually_exclusive_group()
    variants.add_argument("--also-native", type=Path, nargs=2, metavar=("CHECKPOINT", "OUTPUT"),
                          help="Evaluate a second native checkpoint on the same decoded audio")
    variants.add_argument(
        "--relative-phase", action="store_true", help="Independent centroid-mic relative phase input"
    )
    variants.add_argument(
        "--spatial-readout", type=Path, help="Apply the separate train-room-fitted spatial likelihood."
    )
    variants.add_argument(
        "--spatial-feature",
        action="store_true",
        help="Use the separately trained GCC-PHAT token model.",
    )
    variants.add_argument(
        "--microphone-frame",
        action="store_true",
        help="Apply the separately trained four-channel coordinate transform.",
    )
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    if "dev" in a.part and not (a.cache or a.archive):
        p.error("Dev requires the verified RSL cache or original archive")
    sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    model, hp, _ = train.load_trained_model(a.checkpoint)
    spatial_predict = None
    if a.relative_phase:
        from functools import partial
        import jax
        from phase_fixed_fit import relative_phase

        spatial_predict = partial(predict_directions, model, hp, phase_transform=jax.jit(relative_phase))
    if a.spatial_feature:
        from phase_spatial_feature import inference

        spatial_predict = inference(model, hp)
    if a.spatial_readout:
        from functools import partial
        from phase_spatial_feature import inference
        from phase_spatial_readout import fuse

        calibration = json.loads(a.spatial_readout.read_bytes())
        assert calibration["checkpoint_sha256"] == sha
        spatial_predict = inference(model, hp, readout=partial(fuse, scale=calibration["scale"]))
    other = None
    if a.also_native:
        checkpoint, directory = a.also_native
        if directory.resolve() == a.output.resolve():
            p.error("The second checkpoint needs a distinct output directory")
        directory.mkdir(parents=True, exist_ok=True)
        second, hp2, _ = train.load_trained_model(checkpoint)
        other = second, hp2, hashlib.sha256(checkpoint.read_bytes()).hexdigest(), directory
    for split in a.part:
        if split == "locata":
            locata(model, hp, sha, a.output, a.microphone_frame, spatial_predict)
            if other is not None:
                locata(*other)
        elif split == "dev" and a.archive:
            rsl(
                model,
                hp,
                split,
                None,
                sha,
                a.output,
                a.microphone_frame,
                spatial_predict,
                archive=a.archive,
                verification=a.dev_probes,
                other=other,
            )
        elif split == "dev":
            with (a.cache / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH)
                rsl(model, hp, split, a.cache, sha, a.output, a.microphone_frame, spatial_predict, other=other)
        else:
            rsl(model, hp, split, a.cache, sha, a.output, a.microphone_frame, spatial_predict, other=other)


if __name__ == "__main__":
    main()
