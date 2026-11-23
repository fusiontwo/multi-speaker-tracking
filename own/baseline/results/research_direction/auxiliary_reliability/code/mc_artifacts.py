from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from context import BASE, OUT, PRE, load
from negative_controls import db, residual_fraction, score_pairs
from stream_io import raw_block


def main():
    manifest = (
        pd.read_csv(OUT / "control_manifest.csv").query("kind!='singleton'").reset_index(drop=True)
    )
    records = load(PRE / "recordings.json")
    cases = []
    bins = []
    with TemporaryDirectory(dir="/dev/shm") as temp:
        config = Path(temp) / "control.csv"
        manifest.to_csv(config, index=False)
        subprocess.run(
            [
                str(BASE / ".venv-gpu/bin/python"),
                str(Path(__file__).with_name("native_mc_control.py")),
                str(config),
                temp,
            ],
            check=True,
        )
        for i, r in manifest.iterrows():
            with np.load(Path(temp) / f"{i}.npz") as data:
                original = data["original"]
                alternatives = [data["repeated"], data["reversed"]]
                primary_id, aux_id = data["original_ids"]
                slots = [data["repeated_ids"].tolist(), data["reversed_ids"].tolist()]
            if not all(np.isfinite(s).all() for s in [original, *alternatives]):
                continue
            same = all(aux_id in ids for ids in slots)
            events = weak = 0
            whole = False
            for k in [-1, *range(10)]:
                span = slice(None) if k < 0 else slice(k * 1600, (k + 1) * 1600)
                y = original[span, 1]
                level = db(y)
                delta = min(residual_fraction(s[span], y) for s in alternatives)
                # If the original roster slot disappeared, abstain on attribution.
                gain = (
                    min(level - db(s[span, ids.index(aux_id)]) for s, ids in zip(alternatives, slots))
                    if same
                    else np.nan
                )
                effect = same and delta >= 0.5 and gain >= 3
                material = effect and level >= -85
                if k < 0:
                    whole = material
                else:
                    events += int(material)
                    weak += int(effect)
                bins.append(
                    dict(
                        session=r.session,
                        block=r.block,
                        bin=k,
                        same_slot=same,
                        aux_dbfs=level,
                        minimum_gain=gain,
                        minimum_residual=delta,
                        context_effect=effect,
                        material=material,
                    )
                )
            meta = dict(
                session=r.session,
                parent=r.parent,
                block=r.block,
                selection=r.kind,
                model="MCA-local",
                whole_artifact=whole,
                material_bins=events,
                effect_bins=weak,
                same_slot=same,
            )
            cases.append((meta, raw_block(records[r.session], r.block), original))
    pd.DataFrame(bins).to_csv(OUT / "mc_context_evidence.csv", index=False)
    score_pairs(cases).to_csv(OUT / "mc_controls.csv", index=False)


if __name__ == "__main__":
    main()
