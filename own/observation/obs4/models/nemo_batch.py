"""Independent checks for the synthetic acoustic feature cache and padded real batches."""

from models.nemo import Nemotron
from inference.acoustic import compact
from pathlib import Path
import numpy as np
import torch
import json


def compare(a, b):
    r = {}
    for key in ("p", "activity", "h"):
        delta = abs(a[key].astype(float) - b[key].astype(float))
        r[key] = dict(max=float(delta.max()), mean=float(delta.mean()))
    r["slot_changes"] = int(((a["p"] >= 0.5) != (b["p"] >= 0.5)).sum())
    return r


def first(batch):
    return {k: v[:1] for k, v in batch.items()}


def run():
    torch.set_num_threads(2)
    path = Path("results/raw")
    x = np.load(path / "audio_train_0000.npz")["x"][:, :, 0].copy()
    gpu = np.load(path / "ac_train_0000.npz")
    model = Nemotron()
    single = model.infer(x[:1])
    assert x.shape == (16, 92160)
    assert single["p"].shape == (1, 576, 8)
    batch = model.infer(x)
    result = dict(
        first_single_vs_first_cpu16=compare(single, first(batch)),
        cpu16_vs_gpu_cache_compact=compare(compact(batch), gpu),
        first_single_vs_first_gpu_cache_compact=compare(compact(single), first(gpu)),
    )
    print(result)
    modified = x.copy()
    modified[1:] = np.random.default_rng(42).normal(size=x[1:].shape)
    perturbed = model.infer(modified)
    for k in batch:
        np.testing.assert_array_equal(batch[k][0], perturbed[k][0])
    result["all_other_15_rows_replaced_exactly_unchanged_row_0"] = True
    # Real transfer batches zero-pad to the longest recording. The last 1–2
    # chunks can therefore use a zero tail instead of the single-item EOS.
    n = 92160 - 3190
    clip = x[:1, :n]
    padded = x[:1].copy()
    padded[:, n:] = 0
    native = model.infer(clip)
    actual = model.infer(padded)
    n_final = (n + 159) // 160
    n_safe = max(0, (n // 160 - model.future - 1) // model.hop * model.hop)
    for k in native:
        np.testing.assert_array_equal(native[k][:, :n_safe], actual[k][:, :n_safe])
    result["zero_pad_eos"] = dict(
        safe_frames=n_safe,
        total=n_final,
        tail_diff=compare(
            {k: v[:, n_safe:] for k, v in native.items()},
            {k: v[:, n_safe:n_final] for k, v in actual.items()},
        ),
    )
    print(result)
    (path / "nemo_batch_check.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
