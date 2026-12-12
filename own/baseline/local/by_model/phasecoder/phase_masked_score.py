"""Reconstruct speech detection and angular metrics on the four physically verified conditions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_short_speech import SpeechClassifier
from phase_short_speech_fit import load, sha


def run(folder, mask_dir, output):
    meta, x, y, kind, _ = load(folder / "valid.npz", "test")
    classifier = SpeechClassifier(folder / "model.npz", folder / "low-fpr-point.json")
    prob = classifier.score(x)
    enabled = prob >= classifier.threshold
    with np.load(folder / "valid-directions.npz") as z:
        np.testing.assert_array_equal(z["supported"], y)
        np.testing.assert_array_equal(z["kind"], kind)
        broad = z["fused_error"]
    result = {}
    transfer = np.load(mask_dir / "transfer-noisy.npz")
    try:
        for runname in ("scratch-25000", "transfer-noisy"):
            manifest = json.loads((mask_dir / (runname + ".json")).read_text())
            assert (
                manifest["seed"] == meta["seed"]
                and manifest["room_bank"] == meta["bank_sha256"]
            )
            assert (
                meta["require_components"]
                and sha(folder / "valid-directions.npz") == meta["aligned_sha"]
            )
            cells = {}
            with np.load(mask_dir / (runname + ".npz")) as pred:
                t = pred["truth"]
                np.testing.assert_array_equal(t, transfer["truth"])
                for k in ("clean", "mixed", "distractor", "silence"):
                    ix = kind == k
                    active = y[ix]
                    emit = enabled[ix]
                    positive = emit & active
                    row = dict(
                        n=int(ix.sum()),
                        active=int(active.sum()),
                        emitted=int(emit.sum()),
                        false=int((emit & ~active).sum()),
                        no_source_probability=float(1 - prob[ix].mean()),
                    )
                    if k in ("clean", "mixed"):
                        assert active.all()

                        def errors(classes):
                            return abs(
                                (classes.astype(float) * 10 - 180 - t + 180) % 360 - 180
                            )

                        np.testing.assert_allclose(
                            errors(transfer[k][1]), broad[ix], atol=1e-9
                        )
                        err = errors(pred[k][2])
                        row.update(
                            direction_only_hits=int((err <= 10).sum()),
                            all_active_hits=int((positive & (err <= 10)).sum()),
                            conditional_mae=float(err[positive].mean()),
                            conditional_acc10=float((err[positive] <= 10).mean()),
                        )
                    else:
                        assert not active.any()
                    cells[k] = row
            result[runname] = dict(
                cells=cells,
                recall=float(enabled[y].mean()),
                precision=float(y[enabled].mean()),
                all_active_acc10=sum(
                    v.get("all_active_hits", 0) for v in cells.values()
                )
                / int(y.sum()),
            )
    finally:
        transfer.close()
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "mask_dir", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
