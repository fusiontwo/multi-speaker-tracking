"""Bound the RSL development roster effect using the two frozen full PCM acquisitions."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[3]
HERE = BASE / "audit/priority-20261210"
sys.path.insert(0, str(BASE / "local/recipes"))
import phasecoder_paperfaithful_20261202 as evaluation  # noqa: E402


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def score(label):
    folder = evaluation.OUT / label / "rsl"
    index = json.loads((folder / "rsl-dev.json").read_bytes())
    manifest = index["recordings"]
    sha256 = sha(folder / "rsl-dev.npz")
    assert sha256 == index["npz_sha256"]
    with np.load(folder / "rsl-dev.npz", allow_pickle=False) as z:
        ids = z["rec_index"]
        np.testing.assert_array_equal(np.bincount(ids), [r["frames"] for r in manifest])
        truth = z["truth_deg"][:, None]
        np.testing.assert_array_equal(truth.ravel(), np.array([r["azimuth_deg"] for r in manifest])[ids])
        counts = z["webrtc_counts"][:, evaluation.PRIMARY_MODE]
        post = z["post__raw"]
        classes = post.argmax(axis=1)
        table = evaluation.frame_table(post, truth, counts[:, None] / 25, counts == 0, 2 / 3)
        metrics = evaluation.summarize(table, ids, len(manifest))
        eligible = table["speech"] & table["pred"]
        errors = table["err_signed"][eligible]
        scored_ids = ids[eligible]
        angular_roster = {}
        # RSL is described as a 10-degree grid in the paper, but the public archive also contains 5-degree offsets.
        for group, selected in {
            "all": np.ones(len(errors), dtype=bool),
            "on_10_degree_grid": truth.ravel()[eligible] % 10 == 0,
            "offset_by_5_degrees": truth.ravel()[eligible] % 10 == 5,
        }.items():
            angles = errors[selected]
            groups = scored_ids[selected]
            den = np.bincount(groups, minlength=len(manifest))
            included = den > 0

            def avg(values):
                totals = np.bincount(groups, weights=values, minlength=len(manifest))
                return float((totals[included] / den[included]).mean())

            angular_roster[group] = dict(
                recordings=int(included.sum()),
                frames=len(angles),
                exact_10_degree_frames=int((angles == 10).sum()),
                macro_mae=avg(angles),
                macro_acc_le_10=100 * avg(angles <= 10),
                macro_acc_lt_10=100 * avg(angles < 10),
            )
        assert np.isclose(
            angular_roster["all"]["macro_acc_le_10"],
            metrics["recording_mean"]["conditional_Acc10_percent"],
        )
    macro = metrics["recording_mean"]
    n = macro["conditional_Acc10_percent__recordings"]
    accuracy = macro["conditional_Acc10_percent"]
    # If every currently scored recording is also in the paper, even the most
    # adverse scores for all missing recordings cannot take the mean below this bound.
    unseen = 26199 - len(manifest)
    assert unseen >= 0 and n == macro["conditional_MAE_deg__recordings"]
    return dict(
        archive_sha256=sha256,
        unique_recordings=len({r["member"] for r in manifest}),
        frame_count=len(ids),
        conditional_recordings=n,
        conditional_mae=macro["conditional_MAE_deg"],
        conditional_acc10=accuracy,
        model_detections=dict(
            denominator="Every frame where the released argmax emits a bearing, compared with the fixed recording target.",
            frames=metrics["pooled"]["model_detected_frames"],
            recordings=macro["model_detected_MAE_deg__recordings"],
            macro_mae=macro["model_detected_MAE_deg"],
            macro_acc10=macro["model_detected_Acc10_percent"],
        ),
        pooled=metrics["pooled"],
        angle_grid_and_threshold=angular_roster,
        extra_recordings_if_superset=unseen,
        acc10_if_only_extra_recordings=[
            accuracy * n / (n + unseen),
            (accuracy * n + 100 * unseen) / (n + unseen),
        ],
        paper_MAE=4.33,
        paper_Acc10=95.54,
    ), classes


if __name__ == "__main__":
    a, ca = score("A")
    b, cb = score("B")
    np.testing.assert_array_equal(ca, cb)
    assert a["unique_recordings"] == b["unique_recordings"] == 25919
    assert (
        a["conditional_mae"] == b["conditional_mae"] and a["conditional_acc10"] == b["conditional_acc10"]
    )
    result = dict(
        source="cached posteriors of two previous raw-audio passes",
        A=a,
        B=b,
        changed_frame_decisions=int(np.count_nonzero(ca != cb)),
        bound_assumptions="same retained recordings, speech mask, per-recording aggregation and decoder; "
        "only the 280 additional recordings may differ, each contributes 0 to 100 percent",
    )
    path = HERE / "phase-rsl-development.json"
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
