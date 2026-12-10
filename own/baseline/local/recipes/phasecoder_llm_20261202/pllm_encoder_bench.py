"""Spatial-token stage timing (PLLM): official PhaseCoder-6M eval_step on the 188 windows of a 30 s 8-channel scene
(random noise input, timing only), batch 128 as in the render, after JIT warm-up. Output checks/encoder-bench-<backend>.json."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402
import pllm_render as R  # noqa: E402
enc = R.Encoder()
rng = np.random.default_rng(0)
rel = rng.uniform(-0.05, 0.05, (8, 3)); rel -= rel.mean(0)
emb = enc.mic_emb(rel)
W = (0.01 * rng.standard_normal((188, C.WIN, 8))).astype(np.float32)
for b in range(0, 188, R.BATCH):
    enc.run(W[b:b + R.BATCH], emb)
ts = []
for rep in range(10):
    t0 = time.time()
    for b in range(0, 188, R.BATCH):
        e, c = enc.run(W[b:b + R.BATCH], emb)
    ts.append(time.time() - t0)
out = dict(backend=enc.backend, windows=188, scene_seconds=30.08, sec_median=float(np.median(ts)), sec_all=ts,
           rtf=float(np.median(ts)) / 30.08)
(C.OUT / f'checks/encoder-bench-{enc.backend}.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out))
