"""Frozen encoder direction probes on physically paired scenes from held-out LibriSpeech speakers."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_subset import layout, room_filter
from phase_pipeline_data import convolution
from phase_room_continue import R, RUN, digest, release_initialization
from phase_reference import public
from phase_fixed_fit import resources
from flax import nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np
import soundfile as sf


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def speech():
    # Fixed selection by ID and signal energy only. One utterance per distinct dev-clean speaker.
    by_speaker = defaultdict(list)
    for p in sorted(R.libri_files("dev-clean")):
        by_speaker[p.stem.split("-")[0]].append(p)
    selected = []
    for speaker, files in sorted(by_speaker.items()):
        for p in files:
            pcm, rate = sf.read(p, dtype="float32")
            assert rate == 16000
            starts = range(R.LH, len(pcm) - 4000 + 1, 4000)
            off = next(
                (
                    i
                    for i in starts
                    if all(np.std(b) > 0.012 for b in np.split(pcm[i : i + 4000], 4))
                ),
                None,
            )
            if off is not None:
                selected.append(
                    (pcm[off - R.LH + 1 : off + 4000], p.stem, speaker, off)
                )
                break
        if len(selected) == 12:
            return selected
    raise ValueError("Insufficient dev-clean speakers")


def scenes():
    pool = speech()
    for panel in (
        "fit",
        "speech",
        "direction",
        "spacing",
        "geometry",
        "permutation",
        "room",
    ):
        records, waves, coords, labels = [], [], [], []
        for speaker_index in range(8) if panel == "fit" else range(8, 12):
            dry, utt, speaker, start = pool[speaker_index]
            for seed in (417, 995):
                xyz = layout(seed + (310 if panel == "geometry" else 0))
                if panel == "spacing":
                    xyz *= 0.72
                for base in range(-165, 180, 30):
                    az = base + (12 if panel == "direction" else 0)
                    theta = np.deg2rad(az)
                    src = np.array([np.cos(theta), np.sin(theta), 0.15])
                    dims = [6, 7.4 if panel == "room" else 6.0, 3.2]
                    h = room_filter(xyz, src, dims, 0.4)
                    wave = convolution(dry, h)
                    order = (
                        [2, 5, 0, 4, 1, 3] if panel == "permutation" else list(range(6))
                    )
                    mic, audio = xyz[order], wave[:, order]
                    # In the local array frame, paired channel/coordinate reordering preserves the bearing.
                    np.testing.assert_allclose(
                        np.degrees(np.arctan2(*(src - mic.mean(0))[[1, 0]])),
                        az,
                        atol=1e-6,
                    )
                    rows = dict(
                        panel=panel,
                        utterance=utt,
                        speaker=speaker,
                        sample=start,
                        array_seed=seed,
                        xyz=mic.tolist(),
                        source=src.tolist(),
                        dimensions=dims,
                        reflection=0.4,
                        speech_sha256=fingerprint(dry),
                        rir_sha256=fingerprint(h[order]),
                        waveform_sha256=fingerprint(audio),
                        azimuth_deg=az,
                    )
                    records.append(rows)
                    waves.append(audio)
                    coords.append(mic)
                    labels.append(az)
        yield panel, np.stack(waves), np.stack(coords), np.array(labels), records


def ridge(x, target, tests):
    # Fixed dual ridge predicting the unit direction. Scale each layer with fit data only.
    mean = x.mean(0)
    centered = x - mean
    scale = max(np.mean(np.sum(centered**2, axis=1)), 1e-12)
    gram = centered @ centered.T
    alpha = np.linalg.solve(
        gram + 0.01 * scale * np.eye(len(x)), target - target.mean(0)
    )
    return {
        k: (v - mean) @ centered.T @ alpha + target.mean(0) for k, v in tests.items()
    }


def run(out):
    resources("gpu", start=True)
    assert jax.default_backend() == "gpu"
    jax.config.update("jax_default_matmul_precision", "highest")
    hp, graph, initial, other, utils = public()
    loader, cfg, _, _ = R.import_official()
    teacher = loader.load_model(checkpoint_path=Path(R.tb.CKPT), hparams=cfg.HParams())
    small, sha = release_initialization(initial)
    _, source_state, _ = nnx.split(teacher, nnx.Param, ...)
    source_params = flatten_dict(nnx.to_pure_dict(source_state))
    mapping = {}
    used = set()
    head_ids = {}
    for i in (0, 4):
        kernel = np.asarray(
            source_params["transformer_block_list", i, "attention", "out", "kernel"]
        )
        head_ids[i] = np.sort(
            np.argsort(np.linalg.norm(kernel.reshape(4, -1), axis=1))[-2:]
        )
    for key, small_tensor in flatten_dict(nnx.to_pure_dict(small)).items():
        src_key = (
            (key[0], (0, 4)[key[1]], *key[2:])
            if key[0] == "transformer_block_list"
            else key
        )
        src_tensor = np.asarray(source_params[src_key])
        mapped = src_tensor
        axis = None
        if src_tensor.shape != small_tensor.shape:
            axis = 1 if key[-1] == "kernel" and key[-2] != "out" else 0
            mapped = np.take(src_tensor, head_ids[src_key[1]], axis=axis)
        np.testing.assert_array_equal(mapped, small_tensor)
        mapping["/".join(map(str, key))] = dict(
            source="/".join(map(str, src_key)),
            axis=axis,
            shape=list(mapped.shape),
            scale=1,
            sha256=fingerprint(mapped),
        )
        used.add(src_key)
    (out / "small-parameter-map.json").write_text(
        json.dumps(
            dict(
                tensors=mapping,
                source_sha256=sha,
                heads={i: v.tolist() for i, v in head_ids.items()},
                omitted=sorted(
                    "/".join(map(str, k)) for k in source_params if k not in used
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    models = {"release": teacher, "compressed": nnx.merge(graph, small, other)}
    identities = {
        "release": sha,
        "compressed": "first and last blocks, two heads each, from " + sha,
    }
    for name, sub, step in (
        ("random_trained", "scratch-rooms", 8192),
        ("compressed_trained", "fresh-release-small", 8192),
        ("progressive_trained", "native-rooms", 13312),
        ("progressive_reset", "fresh-progressive-small", 8192),
        ("paired_rotation", "paired-rotation", 21504),
    ):
        path = RUN / sub / f"weights-{step}.npz"
        models[name] = nnx.merge(graph, R.tree_load(path, initial), other)
        identities[name] = digest(path)

    def stages(net):
        @jax.jit
        def extract(x, m):
            trace = {}
            az, _, _, h = R.forward_logits(net, x, m, stages=trace)
            mag, phase = jnp.split(x, 2, axis=-1)
            patches = jnp.concatenate((mag, phase), axis=2).transpose(0, 1, 3, 2)
            projected = net.proj_layer(patches)
            return {
                **trace,
                "patch_projection": projected.mean((1, 2)),
                "spatial": h,
                "azimuth_logits": az,
            }

        return extract

    extractors = {name: stages(net) for name, net in models.items()}
    features = jax.jit(lambda w: utils.get_mag_phase_features(w, hparams=hp))
    data = defaultdict(lambda: defaultdict(list))
    truth = {}
    manifest = []
    for panel, waves, xyz, labels, rows in scenes():
        truth[panel] = labels
        manifest.extend(rows)
        for i in range(0, len(waves), 8):
            xx = features(waves[i : i + 8])
            mm = R.mpe_batch(xyz[i : i + 8]).astype("f4")
            mag, phase = np.split(np.array(xx), 2, axis=-1)
            # Each channel pair retains its identity. Cross-spectrum includes energy, IPD uses unit magnitude.
            left, right = np.triu_indices(6, 1)
            ipd = np.exp(1j * (phase[..., right] - phase[..., left]))
            for name, value in (
                ("raw_magnitude", mag),
                ("raw_phase", np.exp(1j * phase)),
                ("IPD", ipd),
                ("cross_spectrum", mag[..., left] * mag[..., right] * ipd),
            ):
                avg = value.mean(1)
                vector = (
                    np.stack((avg.real, avg.imag), axis=-1)
                    if np.iscomplexobj(avg)
                    else avg
                )
                data["input/" + name][panel].append(vector.reshape(len(xx), -1))
            for name, fn in extractors.items():
                for stage, v in fn(xx, mm).items():
                    data[name + "/" + stage][panel].append(np.asarray(v))
    out.mkdir(exist_ok=True, parents=True)
    (out / "probe-scenes.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in manifest)
    )
    angles = np.radians(truth["fit"])
    y = np.column_stack((np.cos(angles), np.sin(angles)))
    result = {}
    for key, sets in data.items():
        matrix = {k: np.concatenate(v).astype("f8") for k, v in sets.items()}
        predicted = ridge(matrix.pop("fit"), y, matrix)
        result[key] = {}
        for panel, z in predicted.items():
            error = abs(
                (np.degrees(np.arctan2(z[:, 1], z[:, 0])) - truth[panel] + 180) % 360
                - 180
            )
            result[key][panel] = dict(
                n=len(error), mae=error.mean(), acc10=(error <= 10).mean()
            )
    (out / "direction-probes.json").write_text(
        json.dumps(dict(identities=identities, results=result), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with ExitStack() as stack:
        for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
            lock = stack.enter_context((R.ART / name).open("rb"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.output)
