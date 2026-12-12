"""Verify a supplied Small Orbax/config pair and export its weights for the registered native evaluator."""

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import R
from flax import nnx
import jax
import numpy as np


def export(source, config, out):
    loader, h, _, u = R.import_official()
    supplied = json.loads(config.read_text())
    hp = dataclasses.replace(h.HParams(), **supplied)
    hp_local, *_ = R.build(R.SMALL)
    if hp != hp_local:
        raise ValueError(
            "Supplied configuration differs from local Small; preserve it and update the endpoint before evaluating."
        )
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = loader.load_model(checkpoint_path=source.resolve(), hparams=hp)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    n = sum(a.size for a in jax.tree.leaves(params))
    if n != 1533253:
        raise ValueError(n)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "export"
        dest.mkdir()
        weight = dest / "weights.npz"
        R.tree_save(weight, params)
        local, _, _ = R.load_trained_model(weight)
        rng = np.random.default_rng(7173)
        wave = rng.normal(0, 0.03, (2, 4000, 5)).astype("f4")
        x = u.get_mag_phase_features(wave, hparams=hp)
        m = R.mpe_batch(rng.normal(0, 0.04, (2, 5, 3))).astype("f4")
        a = loader.eval_step(model, x, m)
        b = loader.eval_step(local, x, m)
        diffs = [
            float(abs(np.array(aa) - np.array(bb)).max())
            for aa, bb in zip(a, b, strict=True)
        ]
        for aa, bb in zip(a, b, strict=True):
            np.testing.assert_allclose(aa, bb, rtol=1e-5, atol=1e-6)
        files = {
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.rglob("*"))
            if p.is_file()
        }
        R.write_json(
            dest / "receipt.json",
            dict(
                config=supplied,
                config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                parameters=n,
                files=files,
                weights_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
                native_max_abs=diffs,
                source_revision="7db2e47c4653041d5a526236f6f61e44debf3efa",
            ),
        )
        dest.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("orbax", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    export(a.orbax, a.config, a.output)
