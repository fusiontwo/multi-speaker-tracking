"""Count actual draws, unique physical sources and support-conditioned coverage from saved evidence."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def training(folder):
    rooms, sources, voices, crops, geometries = set(), set(), set(), set(), set()
    noisy_types = {}
    negative_histograms = {}
    scratch = folder.name == "scratch"
    ingredients = {}
    if scratch:
        for block in folder.glob("block-*.json"):
            for slot, voice, offset, _ in read(block)["ingredients"]:
                ingredients[slot] = (voice, offset)
    steps = sorted(folder.glob("draws-*.npz"), key=lambda p: int(p.stem.split("-")[1]))
    examples = 0
    batch = 512 if scratch else 32
    for path in steps:
        with np.load(path, allow_pickle=False) as data:
            if scratch:
                slots = data["slot_and_azimuth"][:, :, 0]
                assert slots.shape[1] == batch
                examples += slots.size
                for slot in np.unique(slots):
                    key = int(slot) % 1500000
                    sources.add(key)
                    rooms.add(key // 2)
                    crops.add(ingredients[slot])
                    voices.add(ingredients[slot][0])
            else:
                draws = data["draws"]
                assert draws.shape[1] == batch
                rows = draws.reshape(-1, draws.shape[-1])
                examples += len(rows)
                pairs = np.unique(rows[:, :2].astype(int), axis=0)
                sources.update(map(tuple, pairs.tolist()))
                rooms.update(pairs[:, 0].tolist())
                names = data["utterances"]
                for voice, offset in np.unique(rows[:, 2:4].astype(int), axis=0):
                    name = str(names[voice])
                    crops.add((name, int(offset)))
                    voices.add(name)
                if folder.name in ("noisy", "distilled-noisy"):
                    phase = (
                        "spread"
                        if folder.name == "distilled-noisy"
                        and int(path.stem.split("-")[1]) > 8192
                        else "grouped"
                    )
                    negatives = draws[:, :, 5].sum(axis=1).astype(int)
                    hist = negative_histograms.setdefault(
                        phase, np.zeros(batch + 1, dtype=int)
                    )
                    hist += np.bincount(negatives, minlength=batch + 1)
                    present = rows[:, 5] == 0
                    interference = rows[:, 8] != 0
                    assert np.all(rows[interference, 10] > 1e-12)
                    assert np.array_equal(rows[:, 11] == 37, ~present)
                    assert np.array_equal(rows[:, 12] == 17, ~present)
                    assert np.array_equal(rows[:, 13] == 12, ~present)
                    for name, mask in (
                        ("clean", present & ~interference),
                        ("mixed", present & interference),
                        ("distractor_only", ~present & interference),
                        ("silence", ~present & ~interference),
                    ):
                        noisy_types[name] = noisy_types.get(name, 0) + int(mask.sum())
    final_step = int(steps[-1].stem.split("-")[1])
    receipt = read(folder / f"step-{final_step}.json")
    expected_updates = final_step - (12288 if folder.name == "distilled" else 0)
    assert examples == batch * expected_updates == receipt["sample_exposure"]
    if not scratch:
        # The source location and array geometry are keyed by a deterministic room ID.
        # Each draw may additionally rotate the scene coordinate frame.
        for p in folder.glob("step-*.json"):
            geometries.update(read(p)["rooms"])
        assert rooms <= set(map(int, geometries))
    return dict(
        updates=expected_updates,
        last_local_step=final_step,
        effective_batch=batch,
        samples=examples,
        source_rirs=len(sources),
        room_geometry_pairs=len(rooms),
        loaded_room_ids=len(geometries) if not scratch else None,
        utterances=len(voices),
        speakers=len({name.split("-")[0] for name in voices}),
        unique_dry_crops=len(crops),
        last_loss=receipt["loss"],
        last_lr=receipt["lr"],
        gpu_training_session_s=receipt[
            "training_session_s" if scratch else "elapsed_training_s"
        ],
        held_clean_hits=sum(
            receipt["panels"][f"held_{c}ch_clean"]["hits"] for c in (4, 6, 8)
        ),
        array_hits=receipt["panels"].get("array", {}).get("hits"),
        noisy_input_counts=noisy_types or None,
        negatives_per_update={k: h.tolist() for k, h in negative_histograms.items()}
        or None,
    )


def coverage(folder):
    result = {}
    for split in ("dev", "test"):
        active = emitted = hits = 0
        with gzip.open(folder / f"rsl-{split}-frames.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                if int(r["vad_active_packets_of_25"]) < 17:
                    continue
                active += 1
                if int(r["class"]) == 37:
                    continue
                emitted += 1
                hits += float(r["angular_error_if_emitted"]) <= 10
        result[split] = dict(active=active, emitted=emitted, hits=hits)
    result["task12"] = dict(active=0, emitted=0, hits=0)
    with (folder / "locata-frames.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["valid_mask"]):
                group = result["task12"]
                group["active"] += 1
                if not int(r["no_source"]):
                    group["emitted"] += 1
                    group["hits"] += float(r["angular_error"]) <= 10
    for entry in result.values():
        entry.update(
            conditional=entry["hits"] / entry["emitted"],
            coverage=entry["emitted"] / entry["active"],
            all_active=entry["hits"] / entry["active"],
        )
    return result


def endpoint_coverage(folder):
    result = {}
    for path in sorted(folder.glob("*/real*/endpoint.json")):
        report = read(path)
        groups = {}
        for split in ("dev", "test"):
            data = report["splits"][split]["native_all_windows"]
            active, emitted, hits = (
                int(data[k]) for k in ("active", "emitted", "any_hits")
            )
            groups[split] = dict(
                active=active,
                emitted=emitted,
                hits=hits,
                conditional_percent=100 * hits / emitted if emitted else None,
                coverage_percent=100 * emitted / active,
                all_active_percent=100 * hits / active,
                quiet=data["quiet"],
                false_active=data["false_active"],
            )
        locata = report["splits"]["locata"]
        groups["locata"] = dict(
            emitted=locata["native_frames"],
            conditional_percent=locata["native_conditional"][1],
            coverage_percent=locata["native_coverage"],
            all_active_percent=locata["native_all_acc10"],
            quiet=locata["quiet_frames"],
            false_active=locata["native_false_active_quiet"],
        )
        result[str(path.parent.relative_to(folder))] = dict(
            sha256=report["checkpoint_sha256"], scores=groups
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    stats = {
        name: training(args.folder / name)
        for name in ("scratch", "transfer", "distilled", "noisy", "distilled-noisy")
    }
    scores = coverage(args.folder.parent / "completion-20261212")
    result = dict(
        training=stats,
        archived_native_speech=scores,
        research_native_speech=endpoint_coverage(args.folder),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
