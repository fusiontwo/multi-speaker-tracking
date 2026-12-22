"""Independent native NeMo CPU check across two FIFO evictions and first compression."""

from models.nemo import Nemotron, n01
import json
import torch
from pathlib import Path
import numpy as np


@torch.inference_mode()
def run():
    m = Nemotron(sdpa=False)
    # 43.20 s = 180 complete chunks, another 0.48s makes end-of-stream irrelevant.
    x = n01()[:, : 160 * 4368]
    z = torch.from_numpy(x)
    mel, length = m.m.process_signal(z, torch.tensor([z.size(1)]))
    s = m.s
    original = s.streaming_update
    rows = []

    def checked(**kwargs):
        state, out = original(**kwargs)
        rows.append(
            (
                len(rows) + 1,
                state.spkcache.shape[1],
                state.fifo.shape[1],
                bool(state.spkcache_compressed),
            )
        )
        assert state.spkcache.size(1) <= 264 and state.fifo.size(1) <= 264
        assert state.spk_perm is None
        return state, out

    s.streaming_update = checked
    ref = m.m.forward_streaming(mel, length, return_logits=True)
    assert rows[87][1:] == (0, 264, False)
    assert rows[88][1:] == (222, 45, False)
    assert rows[162][1:] == (264, 45, True)
    assert len(rows) >= 180
    reference = {
        k: t[0, :4320].numpy() for k, t in zip(("p", "logits", "activity"), ref)
    }
    np.savez(
        "results/raw/nemo_native_prefix.npz",
        **reference,
        state=np.array(rows, dtype=int),
    )
    print("native_done", rows[87], rows[88], rows[162])
    if Path("results/raw/nemo_N01_0.32.npz").exists():
        check()


def check():
    from scipy.special import expit

    ref = np.load("results/raw/nemo_native_prefix.npz")
    candidate = np.load("results/raw/nemo_N01_0.32.npz")
    report = {}
    for k in ["p", "logits", "activity"]:
        expected = ref[k]
        actual = candidate[k][:4320]
        delta = np.abs(actual - expected)
        report[k] = dict(
            mean=float(delta.mean()),
            max=float(delta.max()),
            p99=float(np.quantile(delta, 0.99)),
        )
    report["binary_slot_errors_4320x8"] = int(
        ((ref["p"] > 0.5) != (candidate["p"][:4320] > 0.5)).sum()
    )
    x = candidate["p"]
    logits = candidate["logits"]
    np.testing.assert_allclose(expit(logits), x, atol=1.0e-6)
    assert all(np.isfinite(candidate[k]).all() for k in candidate.keys())
    t = candidate["timings"]
    assert x.shape == (272701, 8) and t.size == 11363
    duration = x.shape[0] / 100
    report.update(
        replay_step_ms=np.percentile(t * 1000, [50, 95, 99]).tolist(),
        steps_above_stride=int((t > 0.24).sum()),
        sum_step_rtf=float(t.sum() / duration),
        positive_s_per_slot=(np.sum(x >= 0.5, axis=0) * 0.01).tolist(),
    )
    print(report)
    Path("results/raw/nemo_native_check.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    import sys

    if "--compare" in sys.argv:
        check()
    else:
        run()
