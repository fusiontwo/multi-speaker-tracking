"""Keep full-precision study vectors, drop unused duplicate *new* taps only."""

import numpy as np
from pathlib import Path


def compact(d):
    p = d / "representations.npz"
    with np.load(p) as z:
        if "acoustic_slots" not in z:
            return
        x = z["spatial"]
    tmp = d / "spatial_only.npz"
    np.savez_compressed(tmp, spatial=x)
    with np.load(tmp) as z:
        assert np.array_equal(z["spatial"], x)
    tmp.replace(p)


if __name__ == "__main__":
    for p in Path("logs/review_v2/extension").glob("*/complete"):
        compact(p.parent)
