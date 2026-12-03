"""Independent CPU rescore of retained continuous-model heads, labels and acoustic controls."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "phasecoder-continuous-rotation"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def angles(source):
    return np.degrees(np.arctan2(source[:, 1], source[:, 0]))


def error(a, b):
    return np.abs(np.rad2deg(np.angle(np.exp(1j * np.deg2rad(a - b)))))


def main():
    doc = json.loads((HERE / "continuous-paired.json").read_text())
    ck = ORIGINAL / "final-params.npz"
    archive = HERE / "continuous-paired.npz"
    assert sha(ck) == doc["checkpoint_sha256"] and sha(archive) == doc["archive_sha256"]
    assert sha(HERE / "CONTINUOUS_PROTOCOL.md") == doc["protocol_sha256"]
    with np.load(ck, allow_pickle=False) as f:
        state = dict(zip(f["__names__"], (f[f"{i:04d}"] for i in range(len(f["__names__"])))))
    original_hist = {}
    with np.load(ORIGINAL / "predictions.npz") as a:
        for key in ["circle_correct", "circle_deranged", "arbitrary_correct", "arbitrary_deranged"]:
            original_hist[key] = np.bincount(a[key][:, 1], minlength=38).tolist()
    head_errors = {}
    with np.load(archive, allow_pickle=False) as z:
        source = z["original_source"]
        truth = angles(source)
        circle = z["circle__mics"]
        heldout = z["circle__observer"][:, 0]
        for name, arm in doc["arms"].items():

            def get(field):
                return z[name + "__" + field]

            world = get("source")
            actual_az = angles(world)
            if name == "world_turn90":
                np.testing.assert_allclose(error(actual_az, truth + 90), 0, atol=1e-9)
            elif name == "world_mirror":
                np.testing.assert_allclose(error(actual_az, -truth), 0, atol=1e-9)
            else:
                np.testing.assert_array_equal(world, source)
            emb = get("embedding")
            for short, layer in [("az", "azimuth"), ("el", "elevation"), ("dist", "dist")]:
                prefix = f"['dense_{layer}']"
                logits = emb @ state[prefix + "['kernel'].value"] + state[prefix + "['bias'].value"]
                head_error = float(np.max(np.abs(logits - get(short + "_logits"))))
                head_errors[layer] = max(head_errors.get(layer, 0), head_error)
                np.testing.assert_allclose(logits, get(short + "_logits"), rtol=1e-5, atol=1e-5)
            lg = get("az_logits")
            forced, full = get("predictions").T
            np.testing.assert_array_equal(lg.argmax(1), full)
            np.testing.assert_array_equal(lg[:, :37].argmax(1), forced)
            deg = forced * 10.0 - 180
            err = error(deg, actual_az)
            active = full != 37
            m = arm["model"]
            assert len(full) == doc["n"] == m["n"]
            assert (np.sum((err <= 10) & active), active.sum(), (~active).sum()) == (
                m["full_hits"],
                m["emitted"],
                m["abstentions"],
            )
            np.testing.assert_allclose(err.mean(), m["forced_mae"])
            if arm["observer"] is not None:
                az, lag, margin = get("observer").T
                oracle = arm["observer"]
                assert (
                    np.isfinite(az).sum() == oracle["measured"]
                    and (error(az, actual_az) <= 10).sum() == oracle["hits"]
                )
                assert (margin <= 0.1).sum() == oracle["ambiguous"]["n"]
        order = z["channel_order"]
        shift = (-order[:, 0]) % 4
        implied = truth - 90 * shift
        wrong = z["coords_deranged__observer"][:, 0]
        relabel = error(heldout, z["joint_permutation__observer"][:, 0])
        rotated = error(heldout + 90, z["world_turn90__observer"][:, 0])
        # The line's physical reflection ambiguity has an exact Cartesian check independent of the search grid.
        line = z["line__mics"]
        axis = line[:, -1] / np.linalg.norm(line[:, -1], axis=1, keepdims=True)
        mirror = 2 * (source * axis).sum(1, keepdims=True) * axis - source
        mirror_error = np.abs(
            np.linalg.norm(source[:, None] - line, axis=2) - np.linalg.norm(mirror[:, None] - line, axis=2)
        ).max()
        assert mirror_error < 1e-12
        # Both the alias and the canonical ordering must be permutations of exactly the same geometry.
        sorted_xy = np.sort(z["arbitrary_xy_9cm__mics"], axis=1)
        np.testing.assert_array_equal(sorted_xy, np.sort(z["arbitrary_xy_9cm_ordered__mics"], axis=1))
        np.testing.assert_array_equal(z["arbitrary_xy__mics"][:, :, :2], z["arbitrary__mics"][:, :, :2])
        np.testing.assert_array_equal(
            z["arbitrary_xy_9cm__mics"][:, :, :2], z["arbitrary_3d_xy9cm__mics"][:, :, :2]
        )
        np.testing.assert_array_equal(z["heights15mm__mics"][:, :, :2], circle[:, :, :2])
        for k in ["circle", "ellipse", "tilt30"]:
            m = z[k + "__mics"]
            aperture = np.linalg.norm(m[:, :, None] - m[:, None, :], axis=-1).max(axis=(1, 2))
            np.testing.assert_allclose(aperture, 0.09, rtol=1e-12, atol=1e-12)
        proof = dict(
            checked_arms=len(doc["arms"]),
            examples_per_arm=doc["n"],
            unique_utterances=len({s["file"] for s in doc["speech"]}),
            peak_absolute_head_reconstruction_error=head_errors,
            original_512_class_histograms=original_hist,
            deranged_observer_hits_against_implied_frame=int((error(wrong, implied) <= 10).sum()),
            observer_joint_relabel_max_deg=float(relabel.max()),
            observer_rigid_turn_deviation_max_deg=float(rotated.max()),
            exact_line_reflection_max_distance_difference_m=float(mirror_error),
            line_reflection_at_least_20_deg=int((error(truth, angles(mirror)) >= 20).sum()),
            geometry_control_checks_passed=True,
            archive_sha256=sha(archive),
        )
    p = HERE / "continuous-rescore.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(proof, indent=1) + "\n")
    os.replace(tmp, p)
    print(json.dumps({k: v for k, v in proof.items() if k != "original_512_class_histograms"}, indent=1))


if __name__ == "__main__":
    main()
