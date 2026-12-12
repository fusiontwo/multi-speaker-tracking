"""Research-only Small + fixed spatial readout and independent activity detector."""

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_continue import R, digest
from phase_scratch import PHYSICAL_SCALE
from phase_small_endpoint import locata, rsl
from phase_spatial_feature import inference
from phase_spatial_readout import fuse
import phase_activity_decoder
from phase_short_speech import SpeechClassifier, features as speech_features


def predictor(
    model,
    hp,
    vad_python,
    detector,
    calibration=None,
    detect=None,
    acoustic_detector=None,
    direction_mask=None,
):
    if direction_mask:
        from phase_masked_direction import inference as masked_inference

        directions = masked_inference(model, hp, direction_mask)
    else:
        directions = inference(model, hp, readout=partial(fuse, scale=PHYSICAL_SCALE))
    if calibration is not None:
        import jax
        import jax.numpy as jnp
        from phase_detection_calibration import probabilities

        _, _, _, utils = R.import_official()

        @jax.jit
        def source_heads(wave, geo):
            x = utils.get_mag_phase_features(wave, hparams=hp)
            az, distance, elevation, _ = model(x, geo, train=False)
            return jnp.stack((az[:, -1], elevation[:, -1], distance[:, -1]), axis=1)

    def predict(windows, xyz):
        if (
            windows.ndim != 3
            or windows.shape[1:] != (4000, len(xyz))
            or xyz.shape[1] != 3
        ):
            raise ValueError(
                "Expected 16 kHz, 250 ms multichannel clips and channel-ordered XYZ in metres"
            )
        if detect is not None:
            activity = detect(windows[:, :, 0])
        else:
            with tempfile.TemporaryDirectory() as td:
                wave = Path(td) / "channel.npy"
                result = Path(td) / "prob.npy"
                np.save(wave, windows[:, :, 0])
                subprocess.run(
                    [
                        vad_python,
                        "-IB",
                        phase_activity_decoder.__file__,
                        "detect",
                        wave,
                        detector,
                        result,
                    ],
                    check=True,
                )
                activity = np.load(result)
        if acoustic_detector is not None:
            probability = acoustic_detector.score(
                speech_features(windows[:, :, 0], activity)
            )
            emit = probability >= acoustic_detector.threshold
        elif calibration is None:
            emit = activity >= 0.5
        else:
            geo = R.mpe_batch(np.broadcast_to(xyz, (32, *xyz.shape))).astype("f4")
            none_heads = []
            for i in range(0, len(windows), 32):
                batch = windows[i : i + 32]
                padded = np.pad(batch, ((0, 32 - len(batch)), (0, 0), (0, 0)))
                none_heads.append(np.asarray(source_heads(padded, geo))[: len(batch)])
            emit = (
                probabilities(calibration, activity, np.concatenate(none_heads))
                >= calibration["threshold"]
            )
        post = directions(windows, xyz)[:, :37]
        conditional = post / np.maximum(post.sum(1, keepdims=True), 1e-30)
        # Adapter for the existing argmax-based endpoint API. The last column
        # encodes the fixed detector's decision, not a calibrated confidence.
        none = np.where(emit, 0.0, 0.51)
        return np.column_stack((conditional * (1 - none[:, None]), none))

    return predict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "vad_python", "detector", "output"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--calibration", type=Path)
    mode.add_argument("--speech-classifier", type=Path)
    p.add_argument("--speech-operating-point", type=Path)
    p.add_argument("--direction-mask", type=Path)
    p.add_argument(
        "--rsl-dev-archive",
        type=Path,
        help="Evaluate only the complete RSL Dev archive",
    )
    p.add_argument("--dev-probes", type=Path)
    a = p.parse_args()
    if a.speech_operating_point and not a.speech_classifier:
        p.error("--speech-operating-point requires --speech-classifier")
    a.output.mkdir(parents=True, exist_ok=True)
    model, hp, _ = R.load_trained_model(a.checkpoint)
    calibration = json.loads(a.calibration.read_text()) if a.calibration else None
    if calibration and (
        calibration["checkpoint"] != digest(a.checkpoint)
        or calibration["detector"] != digest(a.detector)
    ):
        p.error("Calibration model hashes differ from the supplied encoder or VAD")
    from phase_recovery_score import rsl as score_rsl
    from phase_small_endpoint import replay

    sha = digest(a.checkpoint)
    acoustic_detector = (
        SpeechClassifier(a.speech_classifier, a.speech_operating_point)
        if a.speech_classifier
        else None
    )
    if acoustic_detector and acoustic_detector.vad_sha != digest(a.detector):
        p.error("VAD hash differs from the training inputs of the speech classifier")
    identity = dict(
        protocol="modified research decoder; local roster and activity contract",
        checkpoint=sha,
        detector=digest(a.detector),
        calibration_sha256=digest(a.calibration) if a.calibration else None,
        scale=PHYSICAL_SCALE,
    )
    with phase_activity_decoder.activity_worker(a.vad_python, a.detector) as detect:
        if a.direction_mask:
            identity["direction_mask_sha256"] = digest(a.direction_mask)
        if acoustic_detector:
            identity["speech_classifier_sha256"] = digest(a.speech_classifier)
            if a.speech_operating_point:
                identity["operating_point_sha256"] = digest(a.speech_operating_point)
        pred = predictor(
            model,
            hp,
            a.vad_python,
            a.detector,
            calibration,
            detect,
            acoustic_detector,
            a.direction_mask,
        )
        split = "dev" if a.rsl_dev_archive else "test"
        if split == "test":
            locata(model, hp, sha, a.output, spatial_predict=pred)
            identity["locata"] = json.loads(
                (a.output / "small-locata.json").read_text()
            )
        rsl(
            model,
            hp,
            split,
            None,
            sha,
            a.output,
            spatial_predict=pred,
            archive=a.rsl_dev_archive,
            verification=a.dev_probes,
        )
    with np.load(a.output / f"small-{split}-classes.npz") as z:
        identity["rsl_" + split] = score_rsl(
            replay.ARCHIVE / "rsl", split, z["classes"]
        )
    R.write_json(a.output / "scores.json", identity)
