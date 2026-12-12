"""Capture native linear-head logits missing from the archive and audit the rejected LOCATA frames."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_replay as replay  # noqa: E402
from phase_decode import decode  # noqa: E402
from phase_rsl_public import load_release  # noqa: E402

HERE = replay.BASE / "audit/protocol-recovery-20261211"


def summarize(rows):
    active = [r for r in rows if r["eligible"]]
    silent = [r for r in rows if r["silent"]]
    summary = {}
    for mode in ("raw", "gain", "external_count"):
        s = [r[mode] for r in active]
        e = np.array([x["error"] for x in s if x["error"] is not None])
        hits = int((e <= 10).sum())
        ref = sum(r["count"] for r in active)
        detected = sum(x["n"] for x in s)
        quiet = sum(r[mode]["n"] for r in silent)
        true = sum(x["hits"] for x in s)
        summary[mode] = dict(
            active=len(s),
            coverage_pct=100 * len(e) / len(s) if s else None,
            conditional_mae=float(e.mean()) if len(e) else None,
            conditional_acc10=100 * hits / len(e) if len(e) else None,
            all_active_acc10=100 * hits / len(s) if s else None,
            reference_sources=ref,
            cardinality_misses=sum(r["count"] - r[mode]["n"] for r in active),
            silent_frames=len(silent),
            false_positive_sources_on_silence=quiet,
            missed_sources_at10=ref - true,
            false_positive_sources_at10=detected + quiet - true,
            source_acc10=100 * true / ref if ref else None,
        )
    rejected = [r for r in active if r["raw"]["n"] == 0]
    h = sum(r["force_nearest"] <= 10 for r in rejected)
    return dict(
        scores=summary,
        rejected=dict(
            frames=len(rejected),
            forced_top1_near_active=h,
            forced_top1_wrong=len(rejected) - h,
            all_sources_matched_frame_mean_le10=sum(
                r["external_count"]["error"] <= 10 for r in rejected
            ),
            recovered_by_gain=sum(r["gain"]["n"] > 0 for r in rejected),
            gain_direction_correct=sum(
                r["gain"]["n"] > 0 and r["gain"]["error"] <= 10 for r in rejected
            ),
            quantiles={
                k: np.percentile([r[k] for r in rejected], [0, 25, 50, 75, 100]).tolist()
                if rejected
                else []
                for k in ("p_none", "none_minus_best_direction_logit", "raw_dbfs", "force_nearest")
            },
        ),
    )


def capture():
    import jax.numpy as jnp

    with tempfile.TemporaryDirectory() as tmp:
        model, hp = load_release(replay.BASE / "models/phasecoder/source", Path(tmp))
        from phasecoder_jax import utils, phasecoder_model, checkpoint_utils

        records = json.loads((replay.ARCHIVE / "locata/recordings.json").read_bytes())["recordings"]
        arrays = {}
        rows = []
        ids = {}
        for rec in records:
            name = rec["recording"]
            task = name.split("/")[1]
            if task not in ("task1", "task2"):
                continue
            wave, truth, fractions, xyz, info = replay.evaluation.rs.load_recording(
                replay.evaluation.locata_source(name), name
            )
            assert info["files_sha256"] == rec["files_sha256"]
            n = len(truth)
            frames = wave[: n * 4000].reshape(n, 4000, 8)
            emb = phasecoder_model.arbitrary_mic_geometry_embeddings(
                xyz, embedding_dim=hp.transformer_embed_dim
            )
            values = {
                k: []
                for k in (
                    "azimuth_logits",
                    "azimuth",
                    "distance_logits",
                    "distance",
                    "elevation_logits",
                    "elevation",
                )
            }
            for start in range(0, n, 32):
                part = frames[start : start + 32]
                x = np.pad(part, ((0, 32 - len(part)), (0, 0), (0, 0)))
                az, di, el, h = checkpoint_utils.eval_step(
                    model, utils.get_mag_phase_features(jnp.asarray(x), hparams=hp), emb
                )
                for key, probs, head in [
                    ("azimuth", az, model.dense_azimuth),
                    ("distance", di, model.dense_dist),
                    ("elevation", el, model.dense_elevation),
                ]:
                    lg = np.asarray(head(h))[: len(part)]
                    prob = np.asarray(probs)[: len(part)]
                    np.testing.assert_allclose(softmax(lg, axis=1), prob, atol=2e-6, rtol=2e-5)
                    values[key + "_logits"].append(lg)
                    values[key].append(prob)
            values = {k: np.concatenate(v) for k, v in values.items()}
            tag = name.replace("/", "-")
            ids[name] = dict(
                files=info["files_sha256"],
                geometry_max_residual_m=info["rigid_geometry_max_dev_m"],
                nearest_tracker_max_s=info["max_centre_to_tracker_s"],
                sources=info["sources"],
            )
            with np.load(replay.ARCHIVE / "locata" / (tag + ".npz")) as z:
                np.testing.assert_array_equal(truth, z["truth"])
                np.testing.assert_array_equal(fractions, z["vad_fraction"])
                np.testing.assert_array_equal(xyz, z["mic_coordinates_m"])
                np.testing.assert_allclose(values["azimuth"], z["post__raw"], atol=2e-5, rtol=1e-4)
                np.testing.assert_array_equal(values["azimuth"].argmax(1), z["post__raw"].argmax(1))
                gain = z["post__gain"]
                db = z["inlv__raw"]
            activity = fractions >= 2 / 3
            counts = activity.sum(1)
            external = decode(values["azimuth"], counts)
            raw = values["azimuth"]
            lg = values["azimuth_logits"]
            values.update(
                xyz_m=xyz,
                source_vad_fraction=fractions,
                truth_degrees=truth,
                time_center_s=(np.arange(n) + 0.5) * 0.25,
                dbfs=db,
                raw_sample_start=np.arange(n) * 12000,
            )
            for key, v in values.items():
                arrays[tag + "__" + key] = v
            for i in range(n):
                targets = truth[i, activity[i]]
                eligible = len(targets) > 0 and np.isfinite(targets).all()
                silent = not fractions[i].any()
                row = dict(
                    rec=name,
                    task=task,
                    frame=i,
                    count=int(counts[i]),
                    eligible=bool(eligible),
                    silent=bool(silent),
                    p_none=float(raw[i, -1]),
                    none_minus_best_direction_logit=float(lg[i, 37] - lg[i, :37].max()),
                    raw_dbfs=float(db[i]),
                )
                pred = int(raw[i, :37].argmax()) * 10 - 180
                row["force_nearest"] = (
                    float(np.abs((targets - pred + 180) % 360 - 180).min()) if eligible else None
                )
                for mode, dirs in [
                    ("raw", [pred] if raw[i].argmax() != 37 else []),
                    ("gain", [int(gain[i, :37].argmax()) * 10 - 180] if gain[i].argmax() != 37 else []),
                    ("external_count", external[i]),
                ]:
                    errors = []
                    if eligible and len(dirs):
                        dist = np.abs((np.array(dirs)[:, None] - targets[None, :] + 180) % 360 - 180)
                        a, b = linear_sum_assignment(dist)
                        errors = dist[a, b].tolist()
                    row[mode] = dict(
                        n=len(dirs),
                        error=float(np.mean(errors)) if errors else None,
                        hits=sum(v <= 10 for v in errors),
                    )
                rows.append(row)
    assert sum(r["eligible"] and not r["raw"]["n"] for r in rows) == 448
    arrays_path = HERE / "locata-heads.npz"
    np.savez_compressed(arrays_path, **arrays)
    groups = {"all": rows}
    for t in ("task1", "task2"):
        groups[t] = [r for r in rows if r["task"] == t]
    for k in (1, 2, 3):
        groups["active_" + str(k)] = [r for r in rows if r["count"] == k or (k == 3 and r["count"] > 3)]
    report = dict(
        groups={g: summarize(v) for g, v in groups.items()},
        files=ids,
        frames=rows,
        heads_sha256=hashlib.sha256(arrays_path.read_bytes()).hexdigest(),
        notes="Raw/gain singleton uses nearest active direction, external count uses assignment and mean over K. FP on pure silence. Uncertain transition/unknown tracking excluded. At10 source misses/FP count unmatched or inaccurate directions. Raw waveform identified by SHA and original sample offsets.",
    )
    (HERE / "locata-failure.json").write_text(json.dumps(report, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    capture()
