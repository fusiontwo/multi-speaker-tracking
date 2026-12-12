"""Test 250 ms windows tiled from the start of each continuous speech region, using unchanged weights."""

import argparse
import hashlib
import io
import json
from math import gcd
from pathlib import Path
import sys
import tarfile
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_small_endpoint import dev_archive, replay, train
from phase_rsl_public import load_release, predict_directions, CHECKPOINT
from phase_decode import decode
from phase_locata_public import LOCATA_STATIC, digest_roster

BASE = replay.BASE
W = 4000


def starts(mask, width, scale):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8))).reshape(
        -1, 2
    )
    groups = [
        np.arange(a, b - width + 1, width) * scale for a, b in edges if b - a >= width
    ]
    return np.concatenate(groups) if groups else np.empty(0, dtype=int)


def fixed_dev(model, hp, archive, out):
    """Replay every original fixed window and compare each native decision with the previous two runs."""
    meta = replay.ARCHIVE / "rsl"
    rows = json.loads((meta / "rsl-dev.json").read_bytes())["recordings"]
    xyz = np.array(
        json.loads((meta / "array-geometry.json").read_bytes())["meters"], dtype="f4"
    )
    lengths = np.array([r["frames"] for r in rows])
    assert len(rows) == 25919 and lengths.sum() == 208721
    labels = np.full(lengths.sum(), 255, dtype=np.uint8)
    for idx, frames in dev_archive(archive, rows, None):
        labels[idx] = predict_directions(model, hp, frames, xyz).argmax(1)
    assert labels.max() <= 37
    keep = labels != 37
    ids = np.repeat(np.arange(len(rows)), lengths)[keep]
    target = np.array([r["azimuth_deg"] for r in rows])[ids]
    error = abs((labels[keep].astype(int) * 10 - 180 - target + 180) % 360 - 180)
    n = np.bincount(ids, minlength=len(rows))
    included = n > 0

    def macro(values):
        totals = np.bincount(ids, weights=values, minlength=len(rows))
        return float((totals[included] / n[included]).mean())

    changed = {}
    for name in ("A", "B"):
        folder = replay.evaluation.OUT / name / "rsl"
        cached = folder / "rsl-dev.npz"
        ref = json.loads((folder / "rsl-dev.json").read_bytes())
        assert [r["member"] for r in ref["recordings"]] == [r["member"] for r in rows]
        with cached.open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest() == ref["npz_sha256"]
            )
        with np.load(cached) as previous:
            changed[name] = int(
                np.count_nonzero(labels != previous["post__raw"].argmax(1))
            )
    result = dict(
        checkpoint=CHECKPOINT,
        archive_sha256=replay.evaluation.RSL_SHA,
        recordings=len(rows),
        total_windows=int(labels.size),
        scored_frames=int(keep.sum()),
        scored_recordings=int(included.sum()),
        macro_mae=macro(error),
        macro_acc10=100 * macro(error <= 10),
        decisions_different_from_previous=changed,
        decision_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
    )
    np.save(out / "phase-rsl-dev-decisions.npy", labels, allow_pickle=False)
    (out / "phase-rsl-dev.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def rsl(split, archive):
    sys.path.insert(0, str(replay.evaluation.VAD_DIR))
    import webrtcvad

    meta = replay.ARCHIVE / "rsl"
    xyz = np.array(json.loads((meta / "array-geometry.json").read_bytes())["meters"])
    rows = json.loads((meta / f"rsl-{split}.json").read_bytes())["recordings"]
    index = {r["member"]: r for r in rows}

    def extract():
        if split == "test":
            for name in list(index):
                yield (
                    name,
                    replay.rsl_wave_bytes(
                        replay.evaluation.RSL_TEST_META / Path(name).name
                    ),
                )
        else:
            with tarfile.open(archive, mode="r|gz") as tar:
                for m in tar:
                    if m.name in index:
                        yield m.name, tar.extractfile(m).read()

    for name, raw in extract():
        row = index.pop(name)
        assert hashlib.sha256(raw).hexdigest() == row["raw_sha256"]
        rate, pcm = wavfile.read(io.BytesIO(raw))
        ch = 0 if pcm.shape[1] == 4 else 1
        packet = rate // 100
        v = webrtcvad.Vad(0)
        bits = [
            v.is_speech(x.tobytes(), rate)
            for x in pcm[: len(pcm) // packet * packet, ch].reshape(-1, packet)
        ]
        st = starts(bits, 25, 160)
        factor = gcd(rate, 16000)
        wave = resample_poly(
            pcm[:, ch : ch + 4].astype("f4") / 32768,
            16000 // factor,
            rate // factor,
            axis=0,
        )
        yield (
            name,
            wave,
            xyz,
            st,
            np.full((len(st), 1), row["azimuth_deg"], dtype=float),
        )
    assert not index


def locata():
    root = BASE / ".artifacts/data/locata"
    src = replay.evaluation.rs.DirSource(root)
    hashes = {}
    for f in sorted(
        root.glob("*/task[12]/recording*/benchmark2/audio_array_benchmark2.wav")
    ):
        name = str(f.parent.parent.relative_to(root))
        masks = [
            np.loadtxt(p, skiprows=1, dtype=bool, converters=lambda v: bool(int(v)))
            for p in sorted(f.parent.glob("VAD_benchmark2_*.txt"))
        ]
        union = np.any(masks, axis=0)
        # A 16 kHz sample is eligible if all three original 48 kHz samples contain speech.
        st = starts(union[: len(union) // 3 * 3].reshape(-1, 3).all(1), W, 1)
        wave, t, v, xyz, info = replay.evaluation.rs.load_recording(
            src, name, starts_16k=st
        )
        hashes[name] = info["files_sha256"]
        active = v >= 2 / 3
        keep = active.any(1) & np.all(~active | np.isfinite(t), axis=1)
        yield name, wave, xyz, st[keep], np.where(active, t, np.nan)[keep]
    assert digest_roster(hashes) == LOCATA_STATIC


def score(post, truth):
    counts = np.isfinite(truth).sum(1)
    if truth.shape[1] == 1:
        e = abs((post[:, :37].argmax(1) * 10 - 180 - truth[:, 0] + 180) % 360 - 180)
        nearest = e
    else:
        estimates = decode(post, counts)
        e, nearest = [], []
        for p, t, dirs in zip(post, truth, estimates, strict=True):
            t = t[np.isfinite(t)]
            distances = abs((np.asarray(dirs)[:, None] - t + 180) % 360 - 180)
            a, b = linear_sum_assignment(distances)
            e.append(distances[a, b].mean())
            nearest.append(
                abs((p[:37].argmax() * 10 - 180 - t + 180) % 360 - 180).min()
            )
        e = np.asarray(e)
        nearest = np.asarray(nearest)

    def totals(errors):
        return [len(errors), float(errors.sum()), int((errors <= 10).sum())]

    return dict(external_count=totals(e), emitted=totals(nearest[post.argmax(1) != 37]))


def evaluate(split, models, archive, out):
    records, chunks, metadata = {}, [], []

    def flush(xyz):
        if not chunks:
            return
        batch = np.concatenate(chunks)
        if len(batch):
            for key, (model, hp) in models.items():
                post = predict_directions(model, hp, batch, xyz)
                off = 0
                for name, t in metadata:
                    if len(t):
                        records[name][key] = score(post[off : off + len(t)], t)
                    off += len(t)
                assert off == len(post)
        chunks.clear()
        metadata.clear()

    for name, wave, xyz, st, t in (
        locata() if split == "locata" else rsl(split, archive)
    ):
        records[name] = dict(
            frames=len(st),
            starts_sha256=hashlib.sha256(st.astype("<i8").tobytes()).hexdigest(),
        )
        chunks.append(wave[st[:, None] + np.arange(W)])
        metadata.append((name, t))
        if split == "locata" or sum(map(len, chunks)) >= 512:
            flush(xyz)
    flush(xyz)
    assert len(records) == {"dev": 25919, "test": 80, "locata": 31}[split]
    summary = {}
    for model in models:
        summary[model] = {}
        for metric in ("external_count", "emitted"):
            groups = []
            frames = recordings = 0
            for prefix in ("dev/", "eval/") if split == "locata" else ("",):
                rows = [
                    r[model][metric]
                    for name, r in records.items()
                    if name.startswith(prefix) and model in r and r[model][metric][0]
                ]
                frames += sum(n for n, _, _ in rows)
                recordings += len(rows)
                if rows:
                    groups.append(
                        np.mean([[s / n, 100 * h / n] for n, s, h in rows], axis=0)
                    )
            expected_groups = 2 if split == "locata" else 1
            macro = (
                np.mean(groups, axis=0).tolist()
                if len(groups) == expected_groups
                else None
            )
            summary[model][metric] = dict(
                frames=frames, recordings=recordings, macro=macro
            )
    (out / ("speech-onset-" + split + ".json")).write_text(
        json.dumps(
            dict(
                summary=summary,
                checkpoints=list(models),
                rule="tile full windows within uninterrupted speech, no padding, no gain",
                recordings=records,
            ),
            allow_nan=False,
        )
        + "\n"
    )
    print(split, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("splits", nargs="+", choices=["test", "locata", "dev", "fixed-dev"])
    p.add_argument("--small", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    archive = BASE / ".artifacts/data/rsl2019-archive-20261202/RSL2019.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        models = {
            CHECKPOINT: load_release(BASE / "models/phasecoder/source", Path(tmp))
        }
        if args.small:
            train.tb.PRISTINE = (BASE / "models/phasecoder/source").resolve()
            model, hp, _ = train.load_trained_model(args.small)
            models[hashlib.sha256(args.small.read_bytes()).hexdigest()] = (model, hp)
        for split in args.splits:
            if split == "fixed-dev":
                fixed_dev(*models[CHECKPOINT], archive, args.output)
            else:
                evaluate(split, models, archive, args.output)
