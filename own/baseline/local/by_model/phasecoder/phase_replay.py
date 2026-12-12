"""Run the released 6M encoder on the LOCATA static roster and all 80 RSL test recordings."""

import argparse
import hashlib
import io
import importlib.util
import json
import subprocess
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

BASE = Path(__file__).resolve().parents[3]
HERE = BASE / "audit/priority-20261210"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_rsl_public import rsl_wave_bytes  # noqa: E402

sys.path.insert(0, str(BASE / "local/recipes"))
import phasecoder_paperfaithful_20261202 as evaluation  # noqa: E402

ARCHIVE = evaluation.OUT / "A"
THRESHOLD = evaluation.THRESHOLDS[evaluation.PRIMARY_THR]


def counts(post, truth, fractions, grid="signed"):
    table = evaluation.frame_table(post, truth, fractions, (fractions == 0).all(axis=1), THRESHOLD)
    valid = table["speech"]
    predicted = valid & table["pred"]
    angle = evaluation.pv.GRIDS[grid](post[:, :37].argmax(axis=1))
    errors = np.abs((angle[:, None] - truth + 180) % 360 - 180)
    nearest = np.min(np.where((fractions >= THRESHOLD) & np.isfinite(truth), errors, np.inf), axis=1)
    return dict(
        frames=len(post),
        speech=int(valid.sum()),
        predicted=int(predicted.sum()),
        hits=int(np.count_nonzero(nearest[predicted] <= 10)),
        error_sum_deg=float(nearest[predicted].sum()),
    )


def summarize(records):
    utterances = [r for r in records if r["predicted"]]
    speech = sum(r["speech"] for r in records)
    emitted = sum(r["predicted"] for r in records)
    hits = sum(r["hits"] for r in records)
    return dict(
        recordings=len(records),
        recordings_with_direction=len(utterances),
        speech=speech,
        emitted=emitted,
        coverage_pct=100 * emitted / speech,
        hit_pct_all_speech=100 * hits / speech,
        pooled_mae=sum(r["error_sum_deg"] for r in records) / emitted if emitted else None,
        pooled_acc10=100 * hits / emitted if emitted else None,
        macro_mae=np.mean([r["error_sum_deg"] / r["predicted"] for r in utterances])
        if emitted
        else None,
        macro_acc10=100 * np.mean([r["hits"] / r["predicted"] for r in utterances]) if emitted else None,
    )


def compare(new, old):
    assert new.shape == old.shape and np.isfinite(new).all() and np.isfinite(old).all()
    return dict(
        changed_argmax=int(np.count_nonzero(new.argmax(axis=1) != old.argmax(axis=1))),
        max_abs_posterior_delta=float(np.max(np.abs(new - old))),
    )


def paper_mic_order(model):
    """Isolate the paper's frame-major microphone identity from the released repeat operation."""
    from flax import nnx

    source = Path(model.phasecoder_model.__file__).read_text()
    repeat = "jnp.repeat(\n        mic_positional_embedding, num_frames, axis=1\n    )"
    assert source.count(repeat) == 1
    variant = source.replace(repeat, "jnp.tile(mic_positional_embedding, (1, num_frames, 1))")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "frame_major.py"
        path.write_text(variant)
        name = "phasecoder_jax.frame_major"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        graph, _ = nnx.split(module.PhasecoderModel(rngs=nnx.Rngs(params=0), hparams=model.hp))
        _, state = nnx.split(model.model)
        model.model = nnx.merge(graph, state)
        assert evaluation.tb.state_fingerprint(model.model)[1] == model.state_digest
    return hashlib.sha256(variant.encode()).hexdigest()


def soxr_16k(wave):
    channels = wave.shape[1]
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        "48000",
        "-ac",
        str(channels),
        "-i",
        "pipe:0",
        "-af",
        "aresample=16000:resampler=soxr:precision=20",
        "-f",
        "f32le",
        "-c:a",
        "pcm_f32le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd, input=np.ascontiguousarray(wave, dtype="<f4").tobytes())
    out = np.frombuffer(raw, dtype="<f4").reshape(-1, channels)
    expected = (len(wave) + 2) // 3
    assert abs(len(out) - expected) <= 1
    if len(out) < expected:
        out = np.pad(out, ((0, expected - len(out)), (0, 0)))
    return out[:expected]


def replay_locata(model, moving=False, gain=False, soxr=False):
    records = {}
    if gain:
        evaluation.check_frozen_gain()
    manifest = {
        r["file"]: r["sha256"]
        for r in json.loads((evaluation.LOCATA_DIR / "manifest.json").read_bytes())
    }
    tasks = {"task3"} if moving else {"task1", "task2"}
    roster = [r for r in evaluation.LOCATA_RECS if r.split("/")[1] in tasks]
    assert len(set(roster)) == len(roster) == (8 if moving else 31)
    recorded = json.loads((ARCHIVE / "locata/recordings.json").read_bytes())["recordings"]
    historic = {r["recording"]: r["files_sha256"] for r in recorded}
    for rec in roster:
        x, truth, vad, coords, info = evaluation.rs.load_recording(evaluation.locata_source(rec), rec)
        assert info["files_sha256"] == historic[rec]
        if not moving:
            for name, sha in info["files_sha256"].items():
                assert manifest[f"{rec}/benchmark2/{name}"] == sha
        if soxr:
            data = evaluation.locata_source(rec).read(f"{rec}/benchmark2/audio_array_benchmark2.wav")
            assert hashlib.sha256(data).hexdigest() == info["files_sha256"]["audio_array_benchmark2.wav"]
            sr, pcm = wavfile.read(io.BytesIO(data))
            assert sr == 48000 and pcm.dtype.kind == "f" and pcm.shape[1] == 12
            x = soxr_16k(pcm[:, :8])
        frames = x[: len(truth) * 4000].reshape(-1, 4000, 8)
        if gain:
            curve = evaluation.rs.causal_gain_db(
                evaluation.rs.frame_powers(x, len(truth)), evaluation.CONDITIONS["gain"][1]
            )
            frames = frames * (10.0 ** (curve / 20)).astype(np.float32)[:, None, None]
        post = model.run(frames, model.embeddings(coords), batch=32)
        with np.load(ARCHIVE / "locata" / (rec.replace("/", "-") + ".npz"), allow_pickle=False) as old:
            np.testing.assert_array_equal(truth, old["truth"])
            np.testing.assert_array_equal(vad, old["vad_fraction"])
            delta = compare(post, old["post__gain" if gain else "post__raw"])
        records[rec] = dict(
            **counts(post, truth, vad),
            **delta,
            audio_sha256=info["files_sha256"]["audio_array_benchmark2.wav"],
        )
    if moving:
        return dict(records=records, pooled=summarize(list(records.values())))
    # The paper specifies 16 Task 1 and 14 Task 2 recordings. Report every possible one-record omission.
    omissions = {}
    for omit in [r for r in roster if "/task2/" in r]:
        splits = [
            summarize([v for r, v in records.items() if r.startswith(split + "/") and r != omit])
            for split in ("dev", "eval")
        ]
        omissions[omit] = {
            k: sum(s[k] for s in splits) / 2
            for k in ("pooled_mae", "pooled_acc10", "macro_mae", "macro_acc10")
            if all(s[k] is not None for s in splits)
        }
    return dict(
        records=records,
        pooled=summarize(list(records.values())),
        split_equal_weight_leave_one_out=omissions,
        per_split={
            s: summarize([v for r, v in records.items() if r.startswith(s + "/")])
            for s in ("dev", "eval")
        },
    )


def replay_rsl(model, audio_dir, notebook_control=False, soxr=False):
    index = json.loads((ARCHIVE / "rsl/rsl-test.json").read_bytes())["recordings"]
    coords = json.loads((ARCHIVE / "rsl/array-geometry.json").read_bytes())["meters"]
    embeddings = model.embeddings(np.asarray(coords))
    records = {}
    grid_controls = {}
    with np.load(ARCHIVE / "rsl/rsl-test.npz", allow_pickle=False) as archive:
        ids, baseline, vad0 = archive["rec_index"], archive["post__raw"], archive["webrtc_counts"][:, 0]
    for i, item in enumerate(index):
        member = Path(item["member"])
        data = rsl_wave_bytes(audio_dir / member.name)
        digest = hashlib.sha256(data).hexdigest()
        assert digest == item["raw_sha256"]
        sr, pcm = wavfile.read(io.BytesIO(data))
        assert sr == 48000 and pcm.dtype == np.int16 and pcm.shape == (item["samples"], 6)
        mics = pcm[:, 1:5]
        scale = 1 if notebook_control else 32768
        wave = mics.astype(np.float32) / scale
        converted = soxr_16k(wave) if soxr else resample_poly(wave, 1, 3, axis=0)
        n = len(converted) // 4000
        assert n == item["frames"]
        post = model.run(converted[: n * 4000].reshape(n, 4000, 4), embeddings, batch=32)
        decisions, available = evaluation.webrtc_counts(mics[:, 0], sr, n)
        np.testing.assert_array_equal(decisions[:, 0], vad0[ids == i])
        assert np.all(available == 25)
        truth = np.full((n, 1), item["azimuth_deg"])
        records[member.name] = dict(
            **counts(post, truth, decisions[:, :1] / 25),
            **compare(post, baseline[ids == i]),
            audio_sha256=digest,
        )
        labels = post.argmax(1)
        emitted = labels != 37
        # RSL plays one fixed source per recording. Score all model detections against that bearing.
        # This includes detections outside the independent speech mask.
        angles = -180 + 10 * labels[emitted]
        errors = np.abs((angles - item["azimuth_deg"] + 180) % 360 - 180)
        records[member.name]["model_detections"] = dict(
            frames=len(errors),
            outside_speech_mask=int((emitted & (decisions[:, 0] / 25 < THRESHOLD)).sum()),
            error_sum_deg=int(errors.sum()),
            hits=int((errors <= 10).sum()),
        )
        if notebook_control:
            grid_controls[member.name] = {
                "float_colab": counts(baseline[ids == i], truth, decisions[:, :1] / 25, "colab"),
                "cast_colab": counts(post, truth, decisions[:, :1] / 25, "colab"),
            }
        if (i + 1) % 10 == 0:
            print("RSL test", i + 1, flush=True)
    assert len(records) == len(index) == 80
    result = dict(records=records, summary=summarize(list(records.values())))
    emitted = [row["model_detections"] for row in records.values() if row["model_detections"]["frames"]]
    result["model_detections"] = dict(
        denominator="All frames where the 38-way model argmax emits a direction. Fixed target bearing per recording; no external VAD.",
        recordings=len(emitted),
        frames=sum(r["frames"] for r in emitted),
        outside_speech_mask=sum(r["outside_speech_mask"] for r in emitted),
        macro_mae=float(np.mean([r["error_sum_deg"] / r["frames"] for r in emitted]))
        if emitted
        else None,
        macro_acc10=100 * float(np.mean([r["hits"] / r["frames"] for r in emitted]))
        if emitted
        else None,
    )
    if notebook_control:
        result["colab_grid"] = {
            name: summarize([v[name] for v in grid_controls.values()])
            for name in ("float_colab", "cast_colab")
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rsl-test-dir",
        type=Path,
        default=evaluation.RSL_TEST_META,
        help="RSL2019/test_data with original WAVs or lossless FLACs and their RIFF metadata",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--paper-mic-order",
        action="store_true",
        help="apply the microphone ID of each flattened patch; controlled alternative to the release",
    )
    modes.add_argument(
        "--soxr-control",
        action="store_true",
        help="only replace the 48-to-16 kHz FIR resampler with SoXR HQ",
    )
    modes.add_argument(
        "--locata-gain", action="store_true", help="replay the previously frozen causal gain comparator"
    )
    modes.add_argument("--moving", action="store_true", help="replay the separate LOCATA Task 3 result")
    modes.add_argument(
        "--notebook-control",
        action="store_true",
        help="test the two literal WAV-cast and azimuth expressions in the upstream demo on RSL",
    )
    args = parser.parse_args()
    evaluation.ensure_env("A")
    model = evaluation.pv.Model()
    layout_sha = None
    if args.notebook_control:
        jobs = [
            (
                "rsl-notebook-control",
                replay_rsl,
                dict(audio_dir=args.rsl_test_dir, notebook_control=True),
            )
        ]
        representation = "native integer PCM cast to float"
    elif args.soxr_control:
        jobs = [
            ("locata-soxr", replay_locata, dict(soxr=True)),
            ("rsl-soxr", replay_rsl, dict(audio_dir=args.rsl_test_dir, soxr=True)),
        ]
        representation = "unit-scale PCM, no gain; FFmpeg SoXR 20-bit precision"
    elif args.paper_mic_order:
        layout_sha = paper_mic_order(model)
        jobs = [
            ("locata-mic-order", replay_locata, {}),
            ("rsl-mic-order", replay_rsl, dict(audio_dir=args.rsl_test_dir)),
        ]
        representation = (
            "unit-scale PCM, no gain; frame-major microphone identity as described in section 3.1"
        )
    elif args.locata_gain:
        jobs = [("locata-gain-control", replay_locata, dict(gain=True))]
        representation = "frozen causal gain"
    elif args.moving:
        jobs = [("locata-moving", replay_locata, dict(moving=True))]
        representation = "unit-scale PCM, no gain"
    else:
        jobs = [
            ("locata", replay_locata, {}),
            ("rsl-test", replay_rsl, dict(audio_dir=args.rsl_test_dir)),
        ]
        representation = "unit-scale PCM, no gain"
    for name, run, kwargs in jobs:
        result = run(model, **kwargs)
        model.check_checkpoint_unchanged()
        result.update(
            state_digest=model.state_digest,
            frame_ms=250,
            input=representation,
            speech_fraction=THRESHOLD,
            threshold_accuracy_deg=10,
            no_source_class=37,
            estimator="conditional on direction; nearest active reference",
        )
        if layout_sha is not None:
            result["modified_model_source_sha256"] = layout_sha
        path = HERE / f"phase-{name}.json"
        temp = path.with_suffix(".pending")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temp.replace(path)
        print(name, result.get("summary", result.get("pooled")), flush=True)


if __name__ == "__main__":
    main()
