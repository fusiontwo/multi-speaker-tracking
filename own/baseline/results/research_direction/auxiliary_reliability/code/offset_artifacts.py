"""Localize real separator context effects after measured source offsets, with two identical-present counterfactuals."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import soundfile as sf

from context import BASE, FS, OUT, PRE, load, stable
from negative_controls import db, residual_fraction, score_pairs
from auxlib import manifests


def choose():
    recordings = load(PRE / "recordings.json")
    meta = manifests()
    items = []
    for sid, r in recordings.items():
        if r["dataset"] != "libricss":
            continue
        dry, _ = sf.read(r["stem"], dtype="float32", always_2d=True)
        active = np.max(np.abs(dry), axis=1) > 1 / 32768
        changes = np.diff(np.r_[True, active, True].astype(int))
        intervals = zip(np.flatnonzero(changes == -1), np.flatnonzero(changes == 1))
        candidates = []
        speech = meta["libricss", sid]["utterances"]
        for lo, hi in intervals:
            start = lo + 800
            if hi - start < FS + 3200 or start < 4 * FS:
                continue
            if any(u["start"] < (start + FS) / FS and u["end"] > start / FS for u in speech):
                continue
            if np.max(np.mean(dry[lo - 4000 : lo] ** 2, axis=0)) < 1e-5:
                continue
            candidates.append(int(start))
        for at in sorted(candidates, key=lambda n: stable(f"offset/{sid}/{n}"))[:12]:
            items.append(dict(session=sid, parent=r["parent"], start=at, raw=r["raw"][0]))
    return pd.DataFrame(items)


def main():
    selection = choose()
    selection.to_csv(OUT / "offset_manifest.csv", index=False)
    with TemporaryDirectory(dir="/dev/shm") as folder:
        config = Path(folder) / "selected.csv"
        selection.to_csv(config, index=False)
        subprocess.run(
            [
                str(BASE / ".venv-gpu/bin/python"),
                str(Path(__file__).with_name("native_control.py")),
                str(config),
                folder,
            ],
            check=True,
        )
        outputs = []
        bins = []
        for at in range(0, len(selection), 12):
            cases = []
            for i, r in selection.iloc[at : at + 12].iterrows():
                with np.load(Path(folder) / f"{i}.npz") as packet:
                    original = packet["original"]
                    alternatives = [packet["counterfactual"], packet["neutral"]]
                x, _ = sf.read(r.raw, start=r.start, frames=FS, dtype="float32")
                events = 0
                whole = False
                weak = 0
                for k in [-1, *range(10)]:
                    span = slice(None) if k < 0 else slice(k * 1600, (k + 1) * 1600)
                    y = original[span, 1]
                    level = db(y)
                    residual = min(residual_fraction(alt[span], y) for alt in alternatives)
                    gain = min(level - db(alt[span, 1]) for alt in alternatives)
                    effect = gain >= 3 and residual >= 0.5
                    material = effect and level >= -85
                    if k < 0:
                        whole = material
                    else:
                        events += int(material)
                        weak += int(effect)
                    bins.append(
                        dict(
                            session=r.session,
                            start=r.start,
                            bin=k,
                            dbfs=level,
                            min_gain_db=gain,
                            min_residual_fraction=residual,
                            context_effect=effect,
                            material=material,
                        )
                    )
                info = dict(
                    session=r.session,
                    parent=r.parent,
                    start=r.start,
                    kind="offset_native",
                    whole_artifact=whole,
                    material_bins=events,
                    effect_bins=weak,
                )
                cases.append((info, x, original))
            outputs.append(score_pairs(cases))
        pd.concat(outputs).to_csv(OUT / "offset_predictions.csv", index=False)
        pd.DataFrame(bins).to_csv(OUT / "offset_evidence.csv", index=False)


if __name__ == "__main__":
    main()
