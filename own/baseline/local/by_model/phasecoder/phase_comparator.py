"""Run the cited GI-DOAEnet PM comparator on the same complete RSL2019 test recordings as PhaseCoder."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_replay as replay  # noqa: E402
from phase_protocol import assigned_error, suppressed_peaks  # noqa: E402

RECIPE = replay.BASE / "evidence/inputs/phase-comparator-source-masks-pilot.json"
ROOT = replay.BASE / ".artifacts"
VAD = """
import sys, pathlib
sys.path.insert(0, sys.argv[1])
import webrtcvad
audio=sys.stdin.buffer.read()
v=webrtcvad.Vad(0)
sys.stdout.buffer.write(bytes(v.is_speech(audio[i:i+960],48000) for i in range(0,len(audio)-959,960)))
"""


def metrics(errors):
    return dict(
        n=len(errors), mae_deg=float(errors.mean()), acc10_pct=float(100 * (errors <= 10).mean())
    )


def load_model():
    repo = ROOT / "src/gi-doaenet"
    pinned = json.loads(RECIPE.read_bytes())
    assert (
        subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        == pinned["commit"]
    )
    for f, digest in pinned["code_sha256"].items():
        assert hashlib.sha256((repo / f).read_bytes()).hexdigest() == digest
    ckpt = (repo / "pretrained/GI_DOAEnet_PM.tar").read_bytes()
    assert hashlib.sha256(ckpt).hexdigest() == pinned["checkpoint_sha256"]
    sys.path.insert(0, str(repo))
    from model.main import GI_DOAEnet

    model = GI_DOAEnet(MPE_type="PM").eval()
    model.load_state_dict(
        torch.load(io.BytesIO(ckpt), map_location="cpu", weights_only=True), strict=True
    )
    return model, pinned


def run():
    model, pinned = load_model()
    torch.set_num_threads(2)
    directory = replay.ARCHIVE / "rsl"
    manifest = json.loads((directory / "rsl-test.json").read_bytes())
    geometry = json.loads((directory / "array-geometry.json").read_bytes())
    coords = torch.tensor(geometry["meters"], dtype=torch.float32)[None]
    grid = np.linspace(0.0, 360.0, 360)  # matches target_spatial_spectrum's endpoint-inclusive grid
    with np.load(directory / "rsl-test.npz") as z:
        ids, activity, phase = z["rec_index"], z["webrtc_counts"][:, 0], z["post__raw"]
    records = {}
    for i, row in enumerate(manifest["recordings"]):
        name = Path(row["member"]).name
        wav = replay.rsl_wave_bytes(replay.evaluation.RSL_TEST_META / name)
        assert hashlib.sha256(wav).hexdigest() == row["raw_sha256"]
        sr, pcm = wavfile.read(io.BytesIO(wav))
        assert sr == 48000 and pcm.shape == (row["samples"], 6)
        wave = resample_poly(pcm[:, 1:5].astype(np.float32) / 32768, 1, 3, axis=0)
        packet = subprocess.check_output(
            [str(ROOT / "env/phasecoder/bin/python"), "-IB", "-c", VAD, str(replay.evaluation.VAD_DIR)],
            input=pcm[:, 1].astype("<i2").tobytes(),
        )
        bits = np.frombuffer(packet, dtype=np.uint8)
        n = row["frames"]
        counted = bits[: 25 * n].reshape(n, 25).sum(axis=1)
        np.testing.assert_array_equal(counted, activity[ids == i])
        mask = np.zeros(len(wave), dtype=np.float32)
        expanded = np.repeat(bits, 160)
        mask[: len(expanded)] = expanded
        with torch.inference_mode():
            spectra = model(torch.from_numpy(np.ascontiguousarray(wave.T))[None], coords)[0, -1].numpy()
            native_active = (
                model.STFT.get_vad_framed(torch.from_numpy(mask)[None, None])[0, 0].numpy().astype(bool)
            )
        assert spectra.shape == (360, len(native_active)) and np.isfinite(spectra).all()
        # Native 512-sample analysis windows have centres at (start + 255.5) and hop by 128.
        centers = 128 * np.arange(spectra.shape[1]) + 255.5
        idx = np.searchsorted(centers, 4000 * np.arange(n + 1))
        assert np.all(np.diff(idx) > 0)
        spectrum250 = np.stack([spectra[:, a:b].mean(axis=1) for a, b in zip(idx[:-1], idx[1:])])
        truth = row["azimuth_deg"]

        def angular(angles):
            return np.abs((angles - truth + 180) % 360 - 180)

        active = counted >= 17
        detected = phase[ids == i].argmax(axis=1) != 37
        phase_directions = -180 + 10 * phase[ids == i, :37].argmax(axis=1)
        gi_error = angular(grid[spectrum250.argmax(axis=1)])
        phase_error = angular(phase_directions)
        # Transfer the comparator's active native hops to the PhaseCoder window containing each centre.
        # The terminal partial 250 ms window has no PhaseCoder prediction.
        native_frames = (centers[native_active & (centers < 4000 * n)] // 4000).astype(int)
        emitted_hops = native_frames[detected[native_frames]]
        records[name] = dict(
            sha256=row["raw_sha256"],
            native_8ms=metrics(angular(grid[spectra[:, native_active].argmax(axis=0)])),
            phase_on_comparator_hops=metrics(phase_error[emitted_hops]),
            phase_on_comparator_hops_force_direction=metrics(phase_error[native_frames]),
            gi_250ms=metrics(gi_error[active]),
            phase_250ms_force_direction=metrics(phase_error[active]),
            gi_same_emitted=metrics(gi_error[active & detected]),
            phase_same_emitted=metrics(phase_error[active & detected]),
        )
        if (i + 1) % 5 == 0:
            print("GI-DOAEnet RSL", i + 1, flush=True)
    assert len(records) == 80
    aggregate = {
        k: {m: float(np.mean([v[k][m] for v in records.values()])) for m in ("mae_deg", "acc10_pct")}
        for k in next(iter(records.values()))
        if k != "sha256"
    }
    assert np.isclose(aggregate["phase_same_emitted"]["mae_deg"], 10.262569058221178)
    report = dict(
        experiment="Full continuous recording, released PM weights, raw RSL four microphone channels and native 48 kHz MIC1 WebRTC mode 0. Native hop 8 ms counts speech with release VAD builder. Matched 250 ms control averages the final-layer spectrum over native window centres in each PhaseCoder frame.",
        checkpoint_sha256=pinned["checkpoint_sha256"],
        upstream_commit=pinned["commit"],
        geometry=geometry,
        paper_comparator=dict(mae_deg=9.17, acc10_pct=85.96),
        recording_macro=aggregate,
        recordings=records,
    )
    target = replay.HERE / "phase-rsl-comparator.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(target)


def locata():
    evaluation = replay.evaluation
    model, pin = load_model()
    grid = np.linspace(0, 360, 360)
    torch.set_num_threads(2)
    recorded = json.loads((replay.ARCHIVE / "locata/recordings.json").read_bytes())["recordings"]
    rows = {}
    for row in recorded:
        rec = row["recording"]
        if "/task3/" in rec:
            continue
        source = evaluation.locata_source(rec)

        def read(name):
            data = source.read(f"{rec}/benchmark2/{name}")
            assert hashlib.sha256(data).hexdigest() == row["files_sha256"][name]
            return data

        sr, pcm = wavfile.read(io.BytesIO(read("audio_array_benchmark2.wav")))
        assert sr == 48000 and pcm.shape[1] == 12
        wave = resample_poly(pcm.astype(np.float64), 1, 3, axis=0).astype(np.float32)
        arr = evaluation.rs.table(read("position_array_benchmark2.txt"))
        req = evaluation.rs.table(read("required_time.txt"))
        tracker = evaluation.rs.tod(req)
        rotation = np.stack(
            [arr[f"rotation_{i}{j}"] for i in (1, 2, 3) for j in (1, 2, 3)], axis=-1
        ).reshape(-1, 3, 3)
        origin = np.column_stack([arr[k] for k in "xyz"])
        mic_world = np.stack(
            [np.column_stack([arr[f"mic{i}_{k}"] for k in "xyz"]) for i in range(1, 13)], axis=1
        )
        mic_local = np.einsum("tji,tmj->tmi", rotation, mic_world - origin[:, None])
        times = np.loadtxt(io.BytesIO(read("audio_array_timestamps_benchmark2.txt")), skiprows=1)
        clock = times[:, 3] * 3600 + times[:, 4] * 60 + times[:, 5]
        masks = []
        sources = []
        for speaker in row["sources"]:
            masks.append(
                np.loadtxt(io.BytesIO(read("VAD_benchmark2_" + speaker + ".txt")), skiprows=1)[::3]
            )
            positions = evaluation.rs.table(read("position_source_" + speaker + ".txt"))
            sources.append(
                np.einsum(
                    "tji,tj->ti", rotation, np.column_stack([positions[k] for k in "xyz"]) - origin
                )
            )
        with torch.inference_mode():
            active = (
                model.STFT.get_vad_framed(torch.tensor(np.stack(masks), dtype=torch.float32)[None])[0]
                .numpy()
                .T.astype(bool)
            )
        # Sample centres in the native 48 kHz clock, with clipping used only for the padded last window.
        centers = (128 * np.arange(len(active)) + 255.5) * 3
        stamps = np.interp(centers, np.arange(len(clock)), clock)
        result = {}
        for c in (8, 12):
            valid_pose = (req["valid_flag"] == 1) & np.isfinite(mic_local[:, :c]).all(axis=(1, 2))
            coordinates = mic_local[valid_pose, :c].mean(0)
            coordinates = coordinates - coordinates.mean(axis=0)
            with torch.inference_mode():
                spectra = (
                    model(
                        torch.from_numpy(np.ascontiguousarray(wave[:, :c].T))[None],
                        torch.tensor(coordinates, dtype=torch.float32)[None],
                    )[0, -1]
                    .numpy()
                    .T
                )
            assert spectra.shape == (len(active), 360)
            truth = []
            for loc in sources:
                vec = loc - mic_local[:, :c].mean(axis=1)
                az = np.arctan2(vec[:, 1], vec[:, 0])
                ok = valid_pose & np.isfinite(az)
                t, first = np.unique(tracker[ok], return_index=True)
                angle = np.rad2deg(np.interp(stamps, t, np.unwrap(az[ok][first])))
                right = np.clip(np.searchsorted(t, stamps), 0, len(t) - 1)
                gap = np.minimum(abs(stamps - t[right]), abs(stamps - t[np.maximum(right - 1, 0)]))
                truth.append(
                    np.where((stamps >= t[0]) & (stamps <= t[-1]) & (gap <= 0.25), angle, np.nan)
                )
            truth = np.stack(truth, axis=1)
            eligible = active.any(axis=1) & (~active | np.isfinite(truth)).all(axis=1)
            errors = []
            counts = active[eligible].sum(axis=1)
            for frame in np.flatnonzero(eligible):
                angles = truth[frame, active[frame]]
                pred = suppressed_peaks(spectra[frame], grid, len(angles))
                errors.append(assigned_error(pred, angles))
            errors = np.asarray(errors)
            result[c] = {
                k: metrics(errors[m])
                for k, m in {"all": counts > 0, "single": counts == 1, "overlap": counts > 1}.items()
                if m.any()
            }
        rows[rec] = dict(
            audio_sha256=row["files_sha256"]["audio_array_benchmark2.wav"],
            speakers=len(sources),
            channels=result,
        )
    assert len(rows) == 31

    def aggregate(subset):
        return {
            c: {
                metric: float(np.mean([row["channels"][c]["all"][metric] for row in subset]))
                for metric in ("mae_deg", "acc10_pct")
            }
            for c in (8, 12)
        }

    report = dict(
        scope="31 public static LOCATA recordings, official array-waveform VAD subsampled at 16 kHz and fed to release ConvSTFT. Final continuous spectrum, native 8 ms hop, oracle-active speaker count, 10-degree iterative peak suppression, circular assignment. The 12-channel native comparator and 8-channel diagnostic each use their array centroid.",
        paper_comparator=dict(mae_deg=7.82, acc10_pct=82.48),
        upstream_commit=pin["commit"],
        checkpoint_sha256=pin["checkpoint_sha256"],
        recording_macro=aggregate(rows.values()),
        per_split={
            s: aggregate([row for rec, row in rows.items() if rec.startswith(s + "/")])
            for s in ("dev", "eval")
        },
        recordings=rows,
    )
    out = replay.HERE / "phase-locata-comparator.json"
    temp = out.with_suffix(".pending")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--locata",
        action="store_true",
        help="run the native 12-channel LOCATA comparator and its 8-channel control",
    )
    if parser.parse_args().locata:
        locata()
    else:
        run()
