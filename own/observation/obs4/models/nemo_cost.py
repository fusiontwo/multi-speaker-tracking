"""Analytic forward MACs, dense products and attention only. No power model."""

import json
from pathlib import Path
import numpy as np


def count(chunk, rc):
    lengths = []
    costs = []
    f = c = 0
    for start in range(0, 272701, 8 * chunk):
        new = (min((chunk + rc) * 8, 272701 - start) + 7) // 8
        t = f + c + new
        lengths.append(t)
        stack = 1024 * 512 * new
        tower = 31 * (12 * 512**2 * t + 2 * 512 * t * t)
        project = t * (512 * 192 + 3 * 192 * 1536)
        heads = 8 * t * (192 * 192 + 192 * 8 + 192 * 3)
        costs.append(stack + tower + project + heads)
        f += min(chunk, new)
        if f > 264:
            c = min(c + 222, 264)
            f -= 222
    a = np.array(costs)
    return dict(
        steps=len(a),
        max_tokens=max(lengths),
        mean_tokens=float(np.mean(lengths)),
        maximum_GMAC_step=float(a.max() / 1e9),
        average_GMAC_step=float(a.mean() / 1e9),
        GMAC_audio_second=float(a.sum() / 1e9 / 2727.0008125),
    )


if __name__ == "__main__":
    result = {
        k: count(*v)
        for k, v in {"0.32": (3, 1), "0.64": (6, 2), "1.04": (9, 4)}.items()
    }
    print(result)
    Path("results/raw/nemo_cost.json").write_text(json.dumps(result, indent=2) + "\n")
