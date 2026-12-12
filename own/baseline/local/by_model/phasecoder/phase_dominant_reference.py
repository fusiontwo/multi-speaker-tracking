"""Estimate the dominant LOCATA playback source independently of the PhaseCoder predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, stft

BASE = Path(__file__).resolve().parents[3]
OLD = BASE / "audit/protocol-recovery-20261211"


def spectrum(samples):
    x = resample_poly(samples.astype("f8"), 1, 3, axis=0)
    _, times, values = stft(x.T, 16000, nperseg=512, noverlap=384)
    return times, values.transpose(1, 2, 0)


def energies(folder, row, n):
    def read(path, expected):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        rate, data = wavfile.read(path)
        assert rate == 48000 and data.dtype.kind in "if"
        if data.dtype.kind == "i":
            data = data.astype("f8") / -float(np.iinfo(data.dtype).min)
        return data

    audio = read(folder / "audio_array_benchmark2.wav", row["raw_array_sha256"])
    times, y = spectrum(audio[:, :8])
    dry = []
    for source in row["tracks"]:
        wave = read(
            folder / ("audio_source_" + source["source"] + ".wav"),
            source["playback_sha256"],
        )
        lag = source["waveform_lags"][0]["lag_samples"]
        assert 0 <= lag < len(wave)
        dry.append(np.pad(wave, (lag, 0))[: len(wave)])
    _, x = spectrum(np.stack(dry, axis=1))
    energy = np.zeros((n, len(dry)))
    residual = total = 0.0
    # Estimate frequency responses on alternating one-second blocks. A 32 ms guard
    # keeps calibration STFT windows from crossing into the held-out block.
    for fold in (0, 1):
        side = np.floor(times).astype(int) % 2
        train = (side != fold) & (times % 1 >= 0.032) & (times % 1 <= 0.968)
        test = (side == fold) & (times < n * 0.25)
        a = x[:, train].conj().swapaxes(1, 2)
        gram = a @ x[:, train]
        scale = np.trace(gram, axis1=1, axis2=2).real / len(dry)
        ridge = 1e-5 * np.maximum(scale, scale.max() * 1e-10)
        h = np.linalg.solve(
            gram + ridge[:, None, None] * np.eye(len(dry)), a @ y[:, train]
        )
        image = x[:, test, :, None] * h[:, None, :, :]
        residual += np.sum(abs(y[:, test] - image.sum(2)) ** 2)
        total += np.sum(abs(y[:, test]) ** 2)
        np.add.at(
            energy, (times[test] / 0.25).astype(int), (abs(image) ** 2).sum(axis=(0, 3))
        )
    return energy, float(1 - residual / total)


def run():
    source = json.loads(
        (BASE / "evidence/inputs/phase-locata-source-clock.json").read_bytes()
    )
    info = json.loads((OLD / "locata-failure.json").read_bytes())["files"]
    archive = BASE / ".artifacts/outputs/phasecoder-paperfaithful-20261202/A/locata"
    archived = {
        r["recording"]: r
        for r in json.loads((archive / "recordings.json").read_bytes())["recordings"]
    }
    recordings = {}
    with np.load(OLD / "locata-heads.npz") as z:
        for row in source["rows"]:
            file = Path(row["recording"])
            rec = str(file.parent.parent)
            tag = rec.replace("/", "-") + "__"
            az = z[tag + "azimuth"]
            truth = z[tag + "truth_degrees"]
            active = z[tag + "source_vad_fraction"] >= 2 / 3
            assert [s["source"] for s in row["tracks"]] == info[rec]["sources"]
            power, r2 = energies(
                BASE / ".artifacts/data/locata" / file.parent, row, len(az)
            )
            ok = active.any(1) & np.all(~active | np.isfinite(truth), axis=1)
            idx = np.flatnonzero(ok)
            best = np.argmax(np.where(active, power, -np.inf), axis=1)
            direction = az[:, :37].argmax(1) * 10 - 180
            error = abs((direction[idx] - truth[idx, best[idx]] + 180) % 360 - 180)
            emitted = az[idx].argmax(1) != 37
            overlap = active[idx].sum(1) > 1
            recordings[rec] = dict(
                held_out_mixture_r2=r2,
                valid_frames=idx.tolist(),
                dominant_source_indices=best[idx].tolist(),
                overlap=overlap.tolist(),
                forced_error_deg=error.tolist(),
                native_emitted=emitted.tolist(),
            )
            stored = archive / (rec.replace("/", "-") + ".npz")
            assert (
                hashlib.sha256(stored.read_bytes()).hexdigest()
                == archived[rec]["npz_sha256"]
            )
            with np.load(stored) as post:
                np.testing.assert_array_equal(az.argmax(1), post["post__raw"].argmax(1))
                np.testing.assert_allclose(truth, post["truth"], equal_nan=True)
                adjusted = post["post__gain"][idx]
                bearings = adjusted[:, :37].argmax(1) * 10 - 180
                recordings[rec]["gain_error_deg"] = abs(
                    (bearings - truth[idx, best[idx]] + 180) % 360 - 180
                ).tolist()
                recordings[rec]["gain_emitted"] = (adjusted.argmax(1) != 37).tolist()
    assert (
        len(recordings) == 31
        and sum(len(r["valid_frames"]) for r in recordings.values()) == 522
    )
    summary = {}
    for mode, errors_key, mask_key in (
        ("all_speech", "forced_error_deg", None),
        ("native_emitted", "forced_error_deg", "native_emitted"),
        ("gain_all_speech", "gain_error_deg", None),
        ("gain_emitted", "gain_error_deg", "gain_emitted"),
    ):
        pairs, pooled = [], []
        count = hits = 0
        for prefix in ("dev/", "eval/"):
            meeting_scores, split_errors = [], []
            for name, row in recordings.items():
                if name.startswith(prefix):
                    errors = np.asarray(row[errors_key])
                    if mask_key:
                        errors = errors[row[mask_key]]
                    if len(errors):
                        split_errors.append(errors)
                        meeting_scores.append(
                            [errors.mean(), 100 * (errors <= 10).mean()]
                        )
                        count += len(errors)
                        hits += int((errors <= 10).sum())
            pairs.append(np.mean(meeting_scores, axis=0))
            all_errors = np.concatenate(split_errors)
            pooled.append([all_errors.mean(), 100 * (all_errors <= 10).mean()])
        summary[mode] = dict(
            scored_frames=count,
            hits=hits,
            macro=np.mean(pairs, axis=0).tolist(),
            split_equal_frame_pooled=np.mean(pooled, axis=0).tolist(),
        )
    return dict(
        model="official 6M",
        checkpoint="53c4e4fa4618c54f8e656d82b8ab6d3543d04d5429788932a9c9ada776b5f707",
        reference="Highest estimated received power among active tracked sources. Cross-fitted frequency response from original playbacks to eight microphones; reference estimator has no access to predicted azimuths.",
        summary=summary,
        recordings=recordings,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(result["summary"])
