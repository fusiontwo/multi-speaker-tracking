"""Verify CPU frontend identity on all real inputs so native predictions can be reused."""

import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import public
from phase_real_system import recordings
from phase_small_endpoint import dev_archive, replay


def run(archive, probes, output):
    if jax.default_backend() != "cpu":
        raise ValueError("Validate the backend of the stored predictions")
    hp, _, _, _, utils = public()

    @jax.jit
    def tally(w):
        raw = utils.get_mag_phase_features(w, hparams=hp)[:, :, -1, w.shape[-1] :]
        return jnp.sum(raw < 0, axis=(1, 2)), jnp.max(
            jnp.abs(raw - jnp.abs(raw)), axis=(1, 2)
        )

    rows = json.loads((replay.ARCHIVE / "rsl/rsl-dev.json").read_text())["recordings"]
    result = {}
    sets = (
        ("dev", (w for _, w in dev_archive(archive, rows, probes))),
        ("test", (r[0] for r in recordings("test"))),
        ("locata", (r[0] for r in recordings("locata"))),
    )
    for k, arrays in sets:
        windows = changed = coeffs = 0
        max_error = 0.0
        for w in arrays:
            for start in range(0, len(w), 32):
                part = w[start : start + 32]
                x = np.pad(part, ((0, 32 - len(part)), (0, 0), (0, 0)))
                bins, delta = map(np.asarray, tally(x))
                bins, delta = bins[: len(part)], delta[: len(part)]
                windows += len(part)
                changed += int((bins > 0).sum())
                coeffs += int(bins.sum())
                max_error = max(max_error, float(delta.max()))
        result[k] = dict(
            windows=windows,
            changed_windows=changed,
            changed_coefficients=coeffs,
            max_delta=max_error,
        )
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "probes", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
