"""Account for the realized Small training draws without summing independent model branches."""

import argparse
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
    paired = name == "scratch-rooms"
    if paired:
        reference = RUN / "native-rooms"
        assert names == json.loads((reference / "config.json").read_bytes())["files"]
        expected_parts = []
        for part in sorted(reference.glob("draws-*.npz")):
            with np.load(part) as archive:
                expected_parts.append(archive["draws"])
        expected = np.concatenate(expected_parts)
    rows = []
    step = offset
    for path in sorted(folder.glob("draws-*.npz")):
        end = int(path.stem.split("-")[-1])
        with np.load(path) as z:
            assert int(z["first_step"]) == step
            batch_rows = z["draws"]
        assert len(batch_rows) == (end - step) * batch
        if paired:
            np.testing.assert_array_equal(batch_rows, expected[step * batch : end * batch])
        rows.append(batch_rows)
        step = end
    draws = np.concatenate(rows)
    noise_stats = {}
    if paired:
        noise_stats["identical_rows_to_transfer_clean"] = len(draws)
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
    calibrated = kind == (2 if name in ("native-rooms", "native-noisy", "scratch-rooms") else 3)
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
    if name in ("native-rooms", "native-noisy", "scratch-rooms"):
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
        first_order_rooms=int((chunk_kind == 1).sum()) if name in ("native-rooms", "scratch-rooms") else 0,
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


def native_presence():
    """Measure the azimuth head's no-source probability on the same held-out waveforms at each export."""
    import jax
    import jax.numpy as jnp
    from phase_fixed_fit import resources
    from phase_pipeline_subset import make_bank
    from phase_pipeline_train import independent_rooms
    from phase_reference import public
    from phase_scratch import functions

    resources("cpu")
    assert jax.default_backend() == "cpu"
    jax.config.update("jax_default_matmul_precision", "highest")
    hp, graph, initial, rest, utils = context = public()
    predict, _, _, _ = functions(context, "reference")
    features = jax.jit(lambda w: utils.get_mag_phase_features(w, hparams=hp))
    bank, _ = make_bank()
    render = R.make_fns(graph, rest, hp, utils)["wave"]
    bank.update(independent_rooms(render))
    panels = {}
    for key, (wave, xyz, labels, _) in bank.items():
        chunks = [features(w) for w in np.split(wave, 8)]
        panels[key] = np.concatenate(chunks), R.mpe_batch(xyz).astype("f4"), labels[:, 0] != 37
    del bank
    empty = jnp.zeros((8, 1))

    @jax.jit
    def probability(weights, x, geometry):
        az, _, _ = predict(weights, x, geometry, empty)
        return jax.nn.softmax(az, axis=-1)[:, 37]

    output = dict(backend="CPU float32 highest", units="mean azimuth no-source probability", checkpoints={})
    for folder in ("progressive-small", "native-rooms", "scratch-rooms"):
        for path in sorted((RUN / folder).glob("weights-*.npz")):
            weights = R.tree_load(path, initial)
            scores = {}
            for name, (x, geometry, active) in panels.items():
                values = np.concatenate(
                    [
                        np.asarray(probability(weights, a, b))
                        for a, b in zip(np.split(x, 8), np.split(geometry, 8), strict=True)
                    ]
                )
                scores[name] = dict(
                    active=int(active.sum()),
                    mean_active=float(values[active].mean()),
                    mean_inactive=float(values[~active].mean()) if (~active).any() else None,
                )
            output["checkpoints"][str(path.relative_to(RUN))] = dict(sha256=sha(path), panels=scores)
    R.write_json(RUN / "native-presence.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presence", action="store_true", help="Score exported native weights on CPU")
    if parser.parse_args().presence:
        native_presence()
        return
    rows = {
        "array-transfer": totals("array-transfer", 32),
        "progressive-small": totals("progressive-small", 16),
        "native-rooms": totals("native-rooms", 16, 5120),
        "native-noisy": totals("native-noisy", 16),
    }
    if (RUN / "scratch-rooms/weights-8192.npz").exists():
        rows["scratch-rooms"] = totals("scratch-rooms", 16)
    R.write_json(RUN / "transfer-exposures.json", rows)


if __name__ == "__main__":
    main()
