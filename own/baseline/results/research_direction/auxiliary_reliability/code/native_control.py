"""Native SpatialNet output on untouched four-second context and on a background-only history comparator."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from context import FS
from auxlib import SPATIAL, digest
from baselines.spatialnet.system import load_trained

if __name__ == "__main__":
    assert digest(SPATIAL) == "c8171efb401ba7e7f436bb48d392921a28e8bd41c6c8a3ef5fd8178838a50c8c"
    torch.set_num_threads(2)
    model, _ = load_trained(str(SPATIAL), "cuda")
    model.eval()
    with torch.inference_mode():
        for n, row in pd.read_csv(sys.argv[1]).iterrows():
            start = int(row.start) if "start" in row else int(row.block) * FS
            x, _ = sf.read(row.raw, start=start - 3 * FS, frames=4 * FS, dtype="float32")
            background = np.tile(x[-FS:], (4, 1))
            results = []
            histories = [x, background]
            if "start" in row:
                neutral = np.zeros_like(x)
                neutral[-FS:] = x[-FS:]
                histories.append(neutral)
            for inp in histories:
                z = (
                    model(torch.from_numpy(np.ascontiguousarray(inp.T))[None].cuda())[0, :, -FS:]
                    .cpu()
                    .numpy()
                )
                order = np.argsort(-np.mean(z * z, axis=1), kind="stable")
                results.append(z[order].T)
            packet = dict(original=results[0], counterfactual=results[1])
            if len(results) > 2:
                packet["neutral"] = results[2]
            np.savez(Path(sys.argv[2]) / f"{n}.npz", **packet)
