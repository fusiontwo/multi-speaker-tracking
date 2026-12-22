"""Regression vectors and an independent FP64 diagnosis, no speech corpus required."""

from pathlib import Path
import json
import numpy as np
from scout import Scout

root = Path(__file__).parent
diagnostics = {}
with np.load(root / "vectors.npz") as data:
    for m in [7, 8, 16]:
        pcm = data[f"pcm_{m}"]
        for fmt in [0, 1, 2]:
            idx, scores = Scout(fmt).run(pcm)
            np.testing.assert_array_equal(idx, data[f"indices_C_{m}_{fmt}"])
            np.testing.assert_allclose(scores, data[f"scores_C_{m}_{fmt}"], atol=1e-5)
            if fmt == 0:
                np.testing.assert_array_equal(idx, data[f"indices_{m}"])
                np.testing.assert_allclose(scores, data[f"scores_{m}"], atol=1e-5)
        feat = Scout().features(pcm)
        ref = data[f"policy_{m}"]
        np.testing.assert_allclose(feat, data[f"policy_C_{m}"], rtol=2e-5, atol=1e-4)
        # Apply the same comparison to all stress cases. Report failures explicitly.
        failures = ~np.isclose(feat, ref, rtol=2e-5, atol=1e-4)
        # Replicated ramp permits a one-channel FP64 check of the largest discrepancy.
        ramp = pcm[-1, :, 0].reshape(15, 256)[[1, 6, 9, 13]]
        z = np.fft.rfft(ramp * np.hanning(256), axis=1)[:, 5:60:9]
        fp64 = (np.log((abs(z) ** 2).sum(0) + 1e-12) ** 2).mean()
        diag = dict(
            scipy_vs_c_failed_cells_by_case=failures.sum((1, 2)).tolist(),
            scipy_vs_c_max_abs_by_case=abs(feat - ref).max((1, 2)).tolist(),
            ramp_fp64_log_power_second_moment=float(fp64),
            ramp_error_c=abs(float(feat[-1, 0, 1]) - fp64),
            ramp_error_scipy=abs(float(ref[-1, 0, 1]) - fp64),
        )
        diagnostics[m] = diag
        print(m, diag)
(root / "stress-results.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
