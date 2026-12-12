"""Freeze a resumable clean checkpoint and count the actual room, scene and dry crop population."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import functools
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import R, RUN, resources
from phase_pipeline_stream import BLOCK_ROOMS, SEED, UPDATES_PER_BLOCK, Stream, rt60
from phase_pipeline_train import ROOT, PLAN


def pool_counts(slots):
    files = R.libri_files("train-clean-100")

    @functools.lru_cache(maxsize=None)
    def length(index):
        return sf.info(files[index]).frames

    crops = set()
    for slot in slots:
        rng = np.random.default_rng([SEED, int(slot), 41])
        while True:
            index = int(rng.integers(len(files)))
            frames = length(index)
            if frames >= R.FRAME:
                break
        crops.add((index, int(rng.integers(frames - R.FRAME + 1))))
    utterances = {files[i] for i, _ in crops}
    return dict(
        dry_crops=len(crops),
        utterance_files=len(utterances),
        speakers=len({p.parent.parent.name for p in utterances}),
    )


def held(panels, suffix):
    group = [v for k, v in panels.items() if k.startswith("held_") and k.endswith(suffix)]
    count = sum(v["active"] for v in group)
    hist = np.sum([v["native_histogram"] for v in group], axis=0)
    return dict(
        active=count,
        forced_hits=sum(v["hits"] for v in group),
        native_hits=sum(round(v["all_active_hits"] * v["active"]) for v in group),
        mae=sum(v["mae"] * v["active"] for v in group) / count,
        native_histogram=hist.tolist(),
        no_source=int(hist[-1]),
        quiet=sum(v["negatives"] for v in group),
        false_active=sum(v["false_active"] for v in group),
    )


def room_sample():
    source = ROOT / "clean"
    latest = max(int(p.stem.split("-")[-1]) for p in source.glob("update-*.json"))
    for folder in sorted(source.glob("rir-slot-*")):
        manifest = json.loads((folder / "rir-cache.json").read_bytes())
        block = manifest["block"]
        end = (block + 1) * UPDATES_PER_BLOCK
        if end > latest:
            continue
        rows = []
        for name, expected in manifest["files"].items():
            raw = (folder / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                break
            channels = int(Path(name).stem.split("-")[-1])
            with np.load(io.BytesIO(raw)) as shard:
                data = {k: shard[k] for k in ("rir", "length", "off", "room", "rt60")}
            for i, length in enumerate(data["length"]):
                room_id = int(data["room"][i])
                assert room_id // BLOCK_ROOMS == block
                h = data["rir"][data["off"][i] : data["off"][i + 1]].reshape(8, length)
                rows.append(
                    dict(
                        room=room_id,
                        source=i % 2,
                        channels=channels,
                        target=float(data["rt60"][i]),
                        t20=rt60(h[:channels]),
                    )
                )
        else:
            assert len(rows) == 2 * BLOCK_ROOMS
            error = [abs(row["target"] - row["t20"]) for row in rows]
            scores = json.loads((source / f"update-{end}.json").read_bytes())
            R.write_json(
                RUN / f"consumed-room-block-{block}.json",
                dict(
                    step=end,
                    block=block,
                    source_rirs=len(rows),
                    learning_rate=scores["lr"],
                    t20_mae_seconds=float(np.mean(error)),
                    manifest=manifest,
                    sources=rows,
                ),
            )
            print("Consumed block", block, "T20 MAE", np.mean(error))
            return
    raise SystemExit("No complete consumed block available. Retry after the next saved update.")


def record_block_priors(until):
    """Track clean predictions against the azimuth mix in each just-consumed block."""
    from phase_pipeline_stream import NROOMS, SNIPPETS

    source = ROOT / "clean"
    dest = RUN / "block-priors"
    dest.mkdir(exist_ok=True)
    while True:
        latest = max(int(p.stem.split("-")[-1]) for p in source.glob("update-*.json"))
        for folder in source.glob("rir-slot-*"):
            manifest = json.loads((folder / "rir-cache.json").read_bytes())
            block = manifest["block"]
            end = (block + 1) * UPDATES_PER_BLOCK
            out = dest / f"block-{block:05d}.json"
            score = source / f"update-{end}.json"
            if out.exists() or not score.exists() or end > until:
                continue
            azimuths = {}
            candidates = {}
            for name, digest in manifest["files"].items():
                raw = (folder / name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != digest:
                    break
                c = int(Path(name).stem.split("-")[-1])
                with np.load(io.BytesIO(raw)) as shard:
                    ids = 2 * shard["room"] + np.arange(len(shard["room"])) % 2
                    labels, _ = R.source_targets(shard["src"] - shard["mics"][:, :c].mean(axis=1))
                azimuths.update(zip(ids, labels[:, 0], strict=True))
                slots = (ids[:, None] + 2 * NROOMS * np.arange(3)).ravel()
                candidates[c] = slots[slots < SNIPPETS]
            else:
                sampled = []
                for step in range(end - UPDATES_PER_BLOCK, end):
                    for micro in range(32):
                        rng = np.random.default_rng([SEED, step, micro, 0])
                        c = int(rng.integers(3, 9))
                        slots = rng.choice(candidates[c], size=16)
                        sampled.extend(azimuths[i] for i in slots % (2 * NROOMS))
                panels = json.loads(score.read_bytes())["panels"]
                R.write_json(
                    out,
                    dict(
                        block=block,
                        step=end,
                        scenes_before_dropout=len(sampled),
                        requested_azimuth=np.bincount(sampled, minlength=37).tolist(),
                        clean=held(panels, "clean"),
                        noisy=held(panels, "noisy"),
                    ),
                )
        if latest >= until:
            break
        time.sleep(8)


def worker_upgrade():
    """Accept just the measured, byte-identical change from two pools to four shared workers."""
    source = ROOT / "clean"
    allowed = {
        "phase_pipeline_train.py": (
            "d5c23b41382328649cb9a7fd154c9bff2fed029487a796d2c82a35b47f34f016",
            "a2c6a42ab7403903fb2987e47630e9ff2d5dd527f433522c721123a2e29a8efb",
        ),
        "phase_pipeline_stream.py": (
            "5d7638b3ce04e195e9063ac6eae9efc625f6861115f23d62c55eb16e2f92c702",
            "a2a09c7f00225cfa5ecb5404f38a7775d53bc484ba4afbf1ebd7204c37461081",
        ),
    }
    with (source / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads((source / "config.json").read_bytes())
        for name, (before, after) in allowed.items():
            assert config["code_sha256"][name] == before
            assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == after
        with np.load(source / "resume.npz") as state:
            i = list(state["__names__"]).index("[2]")
            step = int(state[f"{i:04d}"])
        block = step // UPDATES_PER_BLOCK
        old = source / f"rir-slot-{block % 2}"
        manifest = json.loads((old / "rir-cache.json").read_bytes())
        assert manifest["block"] == block
        for name, checksum in manifest["files"].items():
            assert hashlib.sha256((old / name).read_bytes()).hexdigest() == checksum
        resources("cpu")
        start = time.monotonic()
        with (
            tempfile.TemporaryDirectory(dir=source) as tmp,
            ProcessPoolExecutor(
                max_workers=4, mp_context=multiprocessing.get_context("spawn")
            ) as workers,
        ):
            stream = Stream(Path(tmp), simulator=workers)
            try:
                stream.prepare(step)
                assert json.loads((Path(tmp) / "rir-cache.json").read_bytes()) == manifest
            finally:
                stream.close()
        R.write_json(source / "config-before-worker-change.json", config)
        R.write_json(
            RUN / "worker-upgrade.json",
            dict(
                step=step,
                complete_manifest=manifest,
                simulation_seconds=time.monotonic() - start,
                changed_sources=allowed,
                resume_sha256=hashlib.sha256((source / "resume.npz").read_bytes()).hexdigest(),
            ),
        )
        config["code_sha256"].update({k: v[1] for k, v in allowed.items()})
        R.write_json(source / "config.json", config)
        print("Verified complete worker replay", block, step)


def freeze():
    source = ROOT / "clean"
    with (source / "resume.npz").open("rb") as latest:
        state_sha = hashlib.file_digest(latest, "sha256").hexdigest()
        latest.seek(0)
        with np.load(latest) as archive:
            keys = {name: f"{i:04d}" for i, name in enumerate(archive["__names__"])}
            step = int(archive[keys["[2]"]])
            slots = np.flatnonzero(np.unpackbits(archive[keys["[4]"]], bitorder="little"))
            rirs = np.unpackbits(archive[keys["[3]"]], bitorder="little")
            weights = {k[3:]: archive[idx] for k, idx in keys.items() if k.startswith("[0]")}
    current = json.loads((source / f"update-{step}.json").read_bytes())
    assert current["scene_slots"] == len(slots) and current["source_rirs"] == rirs.sum()
    assert current["unique_arrays"] == rirs.reshape(-1, 2).any(1).sum()
    assert current["lr"] == R.lr_at(PLAN, 1, step - 1)
    out = RUN / f"clean-{step}"
    out.mkdir(exist_ok=True)
    checkpoint = out / "weights.npz"
    with R.atomic_output(checkpoint, "wb") as f:
        np.savez(
            f,
            __names__=np.array(list(weights)),
            **{f"{i:04d}": a for i, a in enumerate(weights.values())},
        )
    _, _, params_digest = R.load_trained_model(checkpoint)
    curve = []
    for f in [
        source / "initial.json",
        *sorted(source.glob("update-*.json"), key=lambda f: int(f.stem.split("-")[-1])),
    ]:
        row = json.loads(f.read_bytes())
        n = row.get("step", 0)
        if n <= step:
            panels = row.get("panels", row)
            curve.append(
                dict(
                    step=n,
                    loss=row.get("loss"),
                    lr=row.get("lr"),
                    clean=held(panels, "clean"),
                    noisy=held(panels, "noisy"),
                )
            )
    report = {
        k: current[k]
        for k in (
            "step",
            "batch",
            "sample_exposure",
            "source_rirs",
            "scene_slots",
            "unique_arrays",
            "mean_rir_reuse",
            "run_gpu_wall_seconds",
        )
    }
    report.update(
        pool_counts(slots),
        curve=curve,
        resume_sha256=state_sha,
        mean_scene_reuse=current["sample_exposure"] / len(slots),
        measured_wall_hours=current["run_gpu_wall_seconds"] / 3600,
        projected_clean_hours_at_observed_rate=current["run_gpu_wall_seconds"] / step * 670000 / 3600,
        parameter_digest=params_digest,
        weights_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    R.write_json(out / "receipt.json", report)
    print(out, step, report["dry_crops"])


def compare_real(step):
    folder = RUN / f"clean-{step}"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    scores = json.loads((folder / "real/endpoint.json").read_bytes())
    expected = json.loads((RUN / "endpoint-plan.json").read_bytes())["expected"]
    weights = ROOT / "clean" / f"weights-{step}.npz"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert receipt["weights_sha256"] == scores["checkpoint_sha256"] == digest
    splits = {}
    for split, paper in expected.items():
        measured = scores["splits"][split]
        if split == "locata":
            mae, acc = measured["equal_split_macro"]
            sample = dict(
                active=sum(v["active"] for v in measured["recordings"].values()),
                native_emitted=measured["native_frames"],
                native_all_acc=measured["native_all_acc10"],
            )
        else:
            main = measured["gi_known_count_250ms"]
            mae, acc = main["macro_mae"], main["macro_acc10"]
            sample = {k: main[k] for k in ("recordings", "units")}
        splits[split] = dict(
            mae=mae,
            acc10=acc,
            paper_mae=paper[0],
            paper_acc10=paper[1],
            mae_delta=mae - paper[0],
            acc10_delta=acc - paper[1],
            **sample,
        )
    windows = {}
    for path in (ROOT / "clean").glob("update-*.json"):
        n = int(path.stem.split("-")[1])
        if n % 32 or n > step:
            continue
        row = json.loads(path.read_bytes())
        clean = [v for k, v in row["panels"].items() if k.startswith("held_") and k.endswith("clean")]
        ce = np.average([v["head_ce"][0] for v in clean], weights=[v["active"] for v in clean])
        windows.setdefault((n - 1) // 512, []).append([ce, sum(v["hits"] for v in clean), row["loss"]])
    bands = []
    for idx, samples in sorted(windows.items()):
        ce, hits, loss = np.mean(samples, axis=0)
        bands.append(
            dict(
                end=min((idx + 1) * 512, step),
                checkpoints=len(samples),
                mean_dev_az_ce=ce,
                mean_dev_hits=hits,
                mean_training_loss=loss,
            )
        )
    blocks = []
    for path in sorted((RUN / "block-priors").glob("block-*.json")):
        row = json.loads(path.read_bytes())
        if row["step"] > step:
            continue
        requested = np.array(row["requested_azimuth"])
        predicted = np.array(row["clean"]["native_histogram"][:-1])
        if predicted.std():
            blocks.append(
                (
                    row["block"],
                    float(np.corrcoef(requested, predicted)[0, 1]),
                    int(requested[predicted.argmax()] >= np.quantile(requested, 0.75)),
                )
            )
    report = dict(
        checkpoint_sha256=digest,
        independent=splits,
        rolling_validation=bands,
        observed_blocks=len(blocks),
    )
    if blocks:
        report.update(
            first_block=blocks[0][0],
            last_block=blocks[-1][0],
            median_block_correlation=float(np.median([r[1] for r in blocks])),
            top_quartile_count=sum(r[2] for r in blocks),
        )
    R.write_json(folder / "comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room-sample", action="store_true")
    parser.add_argument("--worker-upgrade", action="store_true")
    parser.add_argument("--watch-priors", type=int)
    parser.add_argument("--real-summary", type=int)
    args = parser.parse_args()
    if args.real_summary:
        compare_real(args.real_summary)
    elif args.watch_priors:
        record_block_priors(args.watch_priors)
    elif args.worker_upgrade:
        worker_upgrade()
    elif args.room_sample:
        room_sample()
    else:
        freeze()
