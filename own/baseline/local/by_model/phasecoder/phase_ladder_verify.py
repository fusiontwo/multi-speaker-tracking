"""Rescore new raw predictions independently, including array ambiguity and paired representation readouts."""

import argparse
import json
from pathlib import Path
import numpy as np


def verify(folder):
    scores = json.loads((folder / "scores.json").read_text())["scores"]
    rows = [json.loads(l) for l in (folder / "scenes.jsonl").read_text().splitlines()]
    key = folder / "raw.npz"
    if not key.exists():
        key = folder / "predictions.npz"
    result = {}
    with np.load(key) as z:
        truth = np.array([r["reference_deg"] for r in rows])
        np.testing.assert_array_equal(truth, z["truth"])
        stage = np.array([r["stage"] for r in rows])
        utt = np.array([r["utterance"] for r in rows])
        for model, panels in scores.items():
            prob = z[model]
            if model == "physics":
                angle = prob
            else:
                np.testing.assert_allclose(prob.sum(1), 1, rtol=1e-5)
                angle = 10 * prob[:, :37].argmax(1) - 180
            e = abs((angle - truth + 180) % 360 - 180)
            for s, summary in panels.items():
                m = stage == s
                assert (
                    len(e[m]) == summary["n"]
                    and (e[m] <= 10).sum() == summary["forced_hits"]
                )
                np.testing.assert_allclose(e[m].mean(), summary["forced_mae"])
                if model != "physics":
                    emit = prob.argmax(1) != 37
                    assert (
                        emit[m].sum() == summary["emitted"]
                        and ((e[m] <= 10) & emit[m]).sum() == summary["native_hits"]
                    )
            extra = {}
            if "reflection_equivalent_deg" in rows[0]:
                mirrored = np.array([r["reflection_equivalent_deg"] for r in rows])
                closest = np.minimum(e, abs((angle - mirrored + 180) % 360 - 180))
                extra["mirror_invariant_hits"] = {
                    s: int((closest[stage == s] <= 10).sum()) for s in panels
                }
            for layer in [k for k in z.files if k.startswith(model + "_")]:
                rep = z[layer].astype("f8")
                # Across-voice matching of source positions in one room and on one array.
                # Distance/elevation can vary with position, so this is not an azimuth-only probe.
                cells = {}
                for i, r in enumerate(rows):
                    cells.setdefault(
                        (r["stage"], r["room"], r.get("array")), []
                    ).append(i)
                by_stage = {}
                for (s, _, _), ids in cells.items():
                    names = np.array([rows[i]["source"] for i in ids])
                    ids = np.array(ids)
                    for target in ids:
                        other = utt[ids] != utt[target]
                        candidates = np.unique(names[other])
                        templates = np.array(
                            [rep[ids[other & (names == v)]].mean(0) for v in candidates]
                        )
                        guess = candidates[
                            np.linalg.norm(rep[target] - templates, axis=1).argmin()
                        ]
                        h, n = by_stage.get(s, (0, 0))
                        by_stage[s] = [h + int(guess == rows[target]["source"]), n + 1]
                extra[layer] = by_stage
            result[model] = extra
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps({d.name: verify(d) for d in a.folders}, indent=1) + "\n"
    )
