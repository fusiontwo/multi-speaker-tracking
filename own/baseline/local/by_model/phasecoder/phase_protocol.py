"""Test the dependence of Table 1 metrics on speech selection and overlapping-source scoring."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks, resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_replay as replay  # noqa: E402


def rsl():
    import torch
    from silero_vad import get_speech_timestamps
    import silero_vad

    torch.set_num_threads(1)
    weight = Path(silero_vad.__file__).parent / "data/silero_vad.jit"
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    assert digest == "b178b4bc39467ecd5e9eb0bc6f2fcc291c1cc1cc55a68fea8c0c2c0d5fbbe66c"
    detector = torch.jit.load(str(weight), map_location="cpu").eval()
    directory = replay.ARCHIVE / "rsl"
    manifest = json.loads((directory / "rsl-test.json").read_bytes())
    archive = directory / "rsl-test.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["npz_sha256"]
    with np.load(archive, allow_pickle=False) as z:
        ids, post, activity = z["rec_index"], z["post__raw"], z["webrtc_counts"][:, 0]
    records = {}
    for i, row in enumerate(manifest["recordings"]):
        name = Path(row["member"]).name
        data = replay.rsl_wave_bytes(replay.evaluation.RSL_TEST_META / name)
        assert hashlib.sha256(data).hexdigest() == row["raw_sha256"]
        sr, pcm = wavfile.read(io.BytesIO(data))
        assert sr == 48000 and pcm.dtype == np.int16
        mono = resample_poly(pcm[:, 1].astype(np.float32) / 32768, 1, 3)
        spans = get_speech_timestamps(
            torch.from_numpy(mono),
            detector,
            sampling_rate=16000,
            threshold=0.5,
            min_speech_duration_ms=250,
            min_silence_duration_ms=100,
            speech_pad_ms=30,
        )
        mask = np.zeros(len(mono), dtype=bool)
        for span in spans:
            mask[span["start"] : span["end"]] = True
        n = row["frames"]
        weights = mask[: 4000 * n].reshape(n, 4000).mean(axis=1)
        webrtc = activity[ids == i] / 25
        selected = post[ids == i]
        truth = np.full((n, 1), row["azimuth_deg"])
        a, b = webrtc >= replay.THRESHOLD, weights >= replay.THRESHOLD
        masks = {"webrtc": a, "silero": b, "both": a & b, "webrtc_only": a & ~b, "silero_only": ~a & b}
        records[name] = dict(
            test_type=row["test_type"],
            audio_sha256=row["raw_sha256"],
            **{k: replay.counts(selected, truth, v[:, None].astype(float)) for k, v in masks.items()},
        )

    def aggregate(rows):
        return {k: replay.summarize([row[k] for row in rows]) for k in masks}

    totals = aggregate(records.values())
    assert len(records) == 80 and totals["webrtc"]["speech"] == 13135
    for k in ("speech", "emitted"):
        assert totals["webrtc"][k] == totals["both"][k] + totals["webrtc_only"][k]
        assert totals["silero"][k] == totals["both"][k] + totals["silero_only"][k]
    return dict(
        recordings=records,
        total=totals,
        by_test_type={
            t: aggregate([r for r in records.values() if r["test_type"] == t]) for t in range(1, 5)
        },
        posterior_sha256=manifest["npz_sha256"],
        silero_model_sha256=digest,
        scope="Independent speech-mask control; raw released PhaseCoder predictions, same first physical microphone, 250 ms frames, >=2/3 speech, recording macro.",
    )


def suppressed_peaks(spectrum, grid, count):
    """Iterative max peak selection with the cited Baek 2023 ten-degree margin."""
    remaining = spectrum.copy()
    selected = []
    for _ in range(count):
        k = remaining.argmax()
        assert np.isfinite(remaining[k])
        selected.append(grid[k])
        remaining[np.abs((grid - grid[k] + 180) % 360 - 180) <= 10] = -np.inf
    return np.asarray(selected)


def assigned_error(pred, truth):
    costs = np.abs((pred[:, None] - truth + 180) % 360 - 180)
    i, j = linear_sum_assignment(costs)
    return float(costs[i, j].mean())


def matched_error(scores, truth):
    # The endpoint classes -180 and +180 coincide. Use their maximum to preserve the strongest direction.
    ring = scores[:36].copy()
    ring[0] = max(ring[0], scores[36])
    peaks, _ = find_peaks(np.tile(ring, 3))
    peaks = peaks[(peaks >= 36) & (peaks < 72)] - 36
    if len(peaks) < len(truth):
        return None
    ranked = peaks[np.argsort(-ring[peaks], kind="stable")[: len(truth)]]
    angles = -180 + 10 * ranked
    return assigned_error(angles, truth)


def stats(losses):
    valid = [v for v in losses if v is not None]
    return dict(
        eligible=len(losses), scored=len(valid), error_sum=sum(valid), hits=sum(v <= 10 for v in valid)
    )


def combine(rows):
    n = sum(r["eligible"] for r in rows)
    predicted = sum(r["scored"] for r in rows)
    hits = sum(r["hits"] for r in rows)
    return dict(
        eligible=n,
        scored=predicted,
        coverage_pct=100 * predicted / n if n else None,
        mae_deg=sum(r["error_sum"] for r in rows) / predicted if predicted else None,
        acc10_pct=100 * hits / predicted if predicted else None,
        hit_pct_all_eligible=100 * hits / n if n else None,
    )


def locata():
    old = json.loads((replay.HERE / "phase-locata.json").read_bytes())["records"]
    # Cross-check circular endpoint, a two-source permutation, and an unsupported peak count.
    test = np.zeros(38)
    test[[36, 10]] = [1, 0.8]
    assert matched_error(test, np.array([-80, 180])) == 0
    assert matched_error(test, np.array([-80, 180, 0])) is None
    records = {}
    for rec, previous in old.items():
        path = replay.ARCHIVE / "locata" / (rec.replace("/", "-") + ".npz")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records[rec] = {"archive_sha256": digest}
        with np.load(path, allow_pickle=False) as z:
            truth, activity = z["truth"], z["vad_fraction"] >= replay.THRESHOLD
            valid = activity.any(axis=1) & (~activity | np.isfinite(truth)).all(axis=1)
            assert valid.sum() == previous["speech"]
            active_count = activity.sum(1)
            groups = {
                "all": valid,
                "single": valid & (active_count == 1),
                "overlap": valid & (active_count > 1),
                "two": valid & (active_count == 2),
                "three_or_more": valid & (active_count >= 3),
            }
            records[rec]["reference_sources"] = int(activity.shape[1])
            for name in ("raw", "gain"):
                outputs = z["post__" + name]
                predicted = outputs.argmax(axis=1) != 37
                counts = {}
                for group, mask in groups.items():
                    losses = {
                        k: []
                        for k in (
                            "nearest_emitted",
                            "matched_emitted",
                            "matched_oracle_count",
                            "iterative_emitted",
                            "iterative_oracle_count",
                        )
                    }
                    for n in np.flatnonzero(mask):
                        ref = truth[n, activity[n]]
                        pred = -180 + 10 * outputs[n, :37].argmax()
                        nearest = float(np.abs((pred - ref + 180) % 360 - 180).min())
                        multi = matched_error(outputs[n], ref)
                        iterative = assigned_error(
                            suppressed_peaks(outputs[n, :37], np.arange(-180, 181, 10), len(ref)), ref
                        )
                        losses["iterative_emitted"].append(iterative if predicted[n] else None)
                        losses["iterative_oracle_count"].append(iterative)
                        losses["nearest_emitted"].append(nearest if predicted[n] else None)
                        losses["matched_emitted"].append(multi if predicted[n] else None)
                        losses["matched_oracle_count"].append(multi)
                    counts[group] = {k: stats(v) for k, v in losses.items()}
                records[rec][name] = counts
            assert records[rec]["raw"]["all"]["nearest_emitted"]["hits"] == previous["hits"]

    def reduce(roster):
        return {
            name: {
                g: {
                    k: combine([records[r][name][g][k] for r in roster])
                    for k in records[roster[0]][name][g]
                }
                for g in records[roster[0]][name]
            }
            for name in ("raw", "gain")
        }

    task_two = [r for name, r in records.items() if "/task2/" in name]
    multi = [r["raw"]["three_or_more"]["nearest_emitted"]["eligible"] for r in task_two]
    return dict(
        records=records,
        task_two_roster=dict(
            public_recordings=len(task_two),
            paper_recordings=14,
            recordings_with_three_or_more_active_sources=sum(n > 0 for n in multi),
            three_or_more_frames=sum(multi),
            minimum_such_recordings_in_any_14=sum(n > 0 for n in multi) - (len(multi) - 14),
        ),
        pooled=reduce(list(records)),
        splits={s: reduce([r for r in records if r.startswith(s + "/")]) for s in ("dev", "eval")},
        scope="31 public recordings, source VAD >=2/3 and known tracked angle. One-to-one assignment minimizes mean circular error per frame. Oracle peak-count diagnostic takes K strongest distinct circular local maxima for K reference-active speakers; reports misses when fewer peaks exist. The iterative diagnostic suppresses all angles within 10 degrees of each successive maximum (Baek et al., 2023). Paper subset and decoder unknown.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("rsl", "locata"))
    args = p.parse_args()
    result = rsl() if args.dataset == "rsl" else locata()
    path = replay.HERE / f"phase-{args.dataset}-protocol.json"
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
