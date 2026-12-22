"""Bounded channel sensitivity test. No fitted thresholds or GT in this script."""

import os

os.environ.update(
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="",
)
from models.nemo import Nemotron, N01
import soundfile as sf
import numpy as np
import torch, time

assert os.getpriority(os.PRIO_PROCESS, 0) == 19
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.get_num_threads() == 1 and not torch.cuda.is_available()
files = sorted(N01.parent.glob("A1-mic-*.wav"))[:8]
assert len(files) == 8
audio = np.stack(
    [
        sf.read(path, start=60 * 16000, frames=34 * 3840, dtype="float32")[0]
        for path in files
    ]
)
assert audio.shape == (8, 34 * 3840)
model = Nemotron()
t = time.perf_counter()
p = []
for i, (_, out, _) in enumerate(model.stream(audio)):
    p.append(out["p"])
    if i % 5 == 0:
        print(i, time.perf_counter() - t)
elapsed = time.perf_counter() - t
np.savez(
    "results/raw/nemo_mics.npz",
    p=np.concatenate(p, axis=1),
    elapsed=elapsed,
    mics=[f.name for f in files],
)
print("elapsed", elapsed)
