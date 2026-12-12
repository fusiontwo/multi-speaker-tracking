"""Verify actual clean/noisy scene exposures and the independence of the held-out clean room panel."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_continue import RUN, R, digest


def run(out):
    folder = RUN / "paired-rotation"
    config = json.loads((folder / "config.json").read_bytes())
    names = config["training_files"]
    dev = R.val_pool_files(160)
    dev_names = {p.stem for p in dev}
    dev_speakers = {name.split("-")[0] for name in dev_names}
    with np.load(R.VALBANK) as val:
        validation_rooms = set(val["room"].tolist())
        val_coords = val["mics"][::2]
    all_rooms = set()
    coords = []
    for path in sorted(folder.glob("rooms-*.npz")):
        assert json.loads(path.with_suffix(".json").read_bytes())["sha256"] == digest(
            path
        )
        with np.load(path) as z:
            all_rooms.update(z["room"].tolist())
            coords.extend(z["mics"][::2])
    assert len(all_rooms) == 256 and all_rooms.isdisjoint(validation_rooms)

    # Pairwise distances remove translation, rotation and microphone numbering from this full-array check.
    def signatures(arrays):
        i, j = np.triu_indices(8, 1)
        return {
            np.sort(np.linalg.norm(a[i] - a[j], axis=1)).round(6).tobytes()
            for a in arrays
        }

    assert signatures(val_coords).isdisjoint(signatures(coords))
    result = dict(
        validation=dict(
            speech_split="dev-clean",
            utterances=sorted(dev_names),
            speakers=sorted(dev_speakers),
            rooms=sorted(validation_rooms),
            rir_bank_sha256=digest(R.VALBANK),
        ),
        generated_calibrated_rooms=sorted(all_rooms),
    )
    for name, initial, local_end in (
        ("paired-rotation", 13312, 8192),
        ("paired-noisy", 0, 3072),
    ):
        run = RUN / name
        step = initial + local_end
        with np.load(run / f"weights-{step}.npz") as z:
            assert z.files
        draw = []
        for path in sorted(run.glob("draws-*.npz")):
            with np.load(path) as z:
                draw.append(z["draws"])
        records = np.concatenate(draw)
        assert len(records) == local_end * 16
        file, crop, rir = records[:, :3].T.astype(int)
        speech = {names[i] for i in np.unique(file)}
        speakers = {v.split("-")[0] for v in speech}
        assert speech.isdisjoint(dev_names) and speakers.isdisjoint(dev_speakers)
        native = name == "paired-rotation"
        _, freq = np.unique(np.stack((file, crop), axis=1), axis=0, return_counts=True)
        row = dict(
            optimizer_updates=local_end,
            micro=16 if native else 8,
            accumulation=2,
            effective_batch=32 if native else 16,
            source_draws=len(records),
            inputs=len(records) * (2 if native else 1),
            unique_speech_crops=len(freq),
            unique_utterances=len(speech),
            unique_speakers=len(speakers),
            unique_source_rirs=len(np.unique(rir)),
            calibrated_rooms=len(set(rir[rir >= 0] // 2)),
            hash_verified_full_array_train_dev_overlap=0 if native else None,
            speech_split="train-clean-100",
            speaker_overlap_with_dev=0,
            utterance_overlap_with_dev=0,
            checkpoint_sha256=digest(run / f"weights-{step}.npz"),
            resume_sha256=digest(run / "resume.npz"),
            gpu_wall_s=json.loads(
                (
                    run / (f"step-{step}.json" if native else f"step-{step:05d}.json")
                ).read_bytes()
            )["gpu_wall_seconds"],
        )
        if native:
            row["procedural_rooms"] = int((rir.reshape(-1, 16)[:, 0] < 0).sum())
            row["procedural_arrays"] = len(np.unique(rir[rir < 0]))
        else:
            active = records[:, 4] != 37
            noise = records[:, 5].astype(bool)
            row["population"] = {
                k: int(v.sum())
                for k, v in (
                    ("clean", active & ~noise),
                    ("mixed", active & noise),
                    ("noise", ~active & noise),
                    ("silence", ~active & ~noise),
                )
            }
            row["configured_snr_range_of_mixed"] = list(
                map(
                    float,
                    [
                        records[active & noise, 6].min(),
                        records[active & noise, 6].max(),
                    ],
                )
            )
        result[name] = row
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
