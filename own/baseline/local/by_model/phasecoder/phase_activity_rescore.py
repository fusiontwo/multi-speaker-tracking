"""Apply training-selected speech operating points to identical saved real directions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_activity_decoder import activity_worker
from phase_real_system import recordings, report
from phase_reference import OUT
from phase_room_continue import digest
from phase_short_speech import SpeechClassifier, features


def run(folder, model, point, python, vad):
    clf = SpeechClassifier(model)
    low = SpeechClassifier(model, point)
    assert clf.vad_sha == digest(vad)
    result = {}
    with activity_worker(python, vad) as detect:
        for split, file in [
            ("locata", "verified-locata-classes.npz"),
            ("test", "small-test-classes.npz"),
        ]:
            parts = []
            for wave, *_ in recordings(split):
                mono = wave[:, :, 0]
                parts.append(clf.score(features(mono, detect(mono))))
            prob = np.concatenate(parts)
            with np.load(folder / file) as z:
                old = z["classes"]
            np.testing.assert_array_equal(prob >= clf.threshold, old[:, 1] != 37)
            np.savez_compressed(folder / f"activity-{split}.npz", presence=prob)
            with np.load(OUT / f"system-{split}.npz") as z:
                truth = {k: z[k] for k in ("truth", "valid", "rec", "quiet", "group")}
            actual = report(
                truth, (prob >= low.threshold).astype(int), old[:, :1].astype(int) - 18
            )
            result[split] = actual
    result["model_sha256"] = digest(model)
    result["operating_point_sha256"] = digest(point)
    (folder / "low-fpr.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("folder", "model", "point", "python", "vad"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    run(a.folder, a.model, a.point, a.python, a.vad)
