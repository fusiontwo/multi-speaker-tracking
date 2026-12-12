"""Account for the realized Small training draws without summing independent model branches."""

from pathlib import Path
import hashlib
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import RUN, R


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def totals(name, batch, offset=0):
    folder = RUN / name
    cfg = json.loads((folder / "config.json").read_bytes())
    names = cfg.get("training_files", cfg.get("train_files", cfg.get("files")))
    rows = []
    step = offset
    for path in sorted(folder.glob("draws-*.npz")):
        end = int(path.stem.split("-")[-1])
        with np.load(path) as z:
            assert int(z["first_step"]) == step
            batch_rows = z["draws"]
        assert len(batch_rows) == (end - step) * batch
        rows.append(batch_rows)
        step = end
    draws = np.concatenate(rows)
    noise_stats = {}
    if name == "native-noisy":
        names = json.loads((RUN / "native-rooms/config.json").read_text())["files"]
        noise = draws[:, 5].astype(bool)
        speech = draws[:, 4] != 37
        noise_stats = dict(
            speech_plus_noise=int((speech & noise).sum()),
            noise_only=int((~speech & noise).sum()),
            silence=int((~speech & ~noise).sum()),
        )
        draws = np.column_stack((draws[:, :3], np.full(len(draws), 2), draws[:, 3:5])).astype("i4")
    file, start, rir, kind = draws[:, :4].T
    channels = draws[:, 4] if draws.shape[1] == 6 else np.full(len(draws), 6)
    calibrated = kind == (2 if name in ("native-rooms", "native-noisy") else 3)
    assert (rir[calibrated] >= 0).all() and (rir[~calibrated] < 0).all()
    room_ids = np.unique(rir[calibrated] // 2)
    events = np.unique(np.stack((rir, channels), axis=1), axis=0)
    # Procedural direct/early arrays are drawn per minibatch; the original fixture
    # layout is identical across kind-0 minibatches in the two original experiments.
    chunk_kind = kind.reshape(-1, 16)[:, 0]
    assert np.array_equal(np.repeat(chunk_kind, 16), kind)
    room_layouts = len(np.unique(np.stack((rir[calibrated] // 2, channels[calibrated]), axis=1), axis=0))
    fixed = int(np.any(chunk_kind == 0))
    procedural = int(np.isin(chunk_kind, [1, 2]).sum()) + fixed
    if name in ("native-rooms", "native-noisy"):
        procedural = int((chunk_kind != 2).sum())
    end = json.loads((folder / f"step-{step:05d}.json").read_bytes())
    checkpoints = sorted(folder.glob("weights*.npz"))
    if name == "array-transfer":
        checkpoints = [folder / "native.npz", folder / "relative.npz"]
    utterances = sorted(set(names[i] for i in np.unique(file)))
    return dict(
        **noise_stats,
        optimizer_updates=step - offset,
        initial_optimizer_step=offset,
        final_optimizer_step=step,
        batch=batch,
        sample_exposure=len(draws),
        no_source_training_targets=int((draws[:, -1] == 37).sum()),
        unique_dry_target_crops=len(np.unique(draws[:, :2], axis=0)),
        unique_utterances=len(utterances),
        unique_speakers=len({u.split("-")[0] for u in utterances}),
        physical_calibrated_rooms=len(room_ids),
        first_order_rooms=int((chunk_kind == 1).sum()) if name == "native-rooms" else 0,
        distinct_selected_arrays=procedural + room_layouts,
        unique_source_rirs=len(np.unique(rir)),
        unique_multichannel_rirs=len(events),
        mean_exposures_per_multichannel_rir=len(draws) / len(events),
        calibrated_draws=int(calibrated.sum()),
        calibrated_multichannel_rirs=len(
            np.unique(np.column_stack((rir[calibrated], channels[calibrated])), axis=0)
        ),
        gpu_wall_seconds=end.get("gpu_wall_seconds", end.get("shared_gpu_wall_seconds")),
        gpu_accounting="joint for the two simultaneously compared arms"
        if name == "array-transfer"
        else "one trajectory",
        lr_at_final_update=end["lr"],
        checkpoints_sha256={p.name: sha(p) for p in checkpoints},
        resume_sha256=sha(folder / "resume.npz"),
    )


if __name__ == "__main__":
    rows = {
        "array-transfer": totals("array-transfer", 32),
        "progressive-small": totals("progressive-small", 16),
        "native-rooms": totals("native-rooms", 16, 5120),
        "native-noisy": totals("native-noisy", 16),
    }
    R.write_json(RUN / "transfer-exposures.json", rows)
