"""Time one-batch-ahead host preparation at B512 and check identical AdamW parameters."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import R, resources
from phase_pipeline_train import ROOT, PLAN, measured_gpu, microbatches
from phase_pipeline_stream import Stream
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp
import numpy as np


def run(output):
    resources("gpu", start=True)
    assert jax.default_backend() == "gpu"
    hp, g, initial, rest, utils = ctx = public()
    _, grad, apply, tx = functions(ctx, "reference")
    render = R.make_fns(g, rest, hp, utils)["wave"]
    features = jax.jit(lambda w: utils.get_mag_phase_features(w, hparams=hp))
    add = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b))
    div = jax.jit(lambda a: jax.tree.map(lambda v: v / 32, a))
    empty = jnp.zeros((16, 1))
    saved = ROOT / "clean/rir-slot-0"
    block = json.loads((saved / "rir-cache.json").read_bytes())["block"]
    ans = {}
    for overlap in (False, True):
        w = initial
        mom = tx.init(w)
        stats = []
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            folder = Path(tmp)
            for p in saved.iterdir():
                if p.is_file():
                    shutil.copyfile(p, folder / p.name)
            stream = Stream(folder)
            try:
                start = time.monotonic()
                stream.prepare(block * 32)
                load = time.monotonic() - start
                for j in range(10):
                    resources("gpu")
                    step = block * 32 + j
                    start = time.monotonic()
                    h = None
                    batches = microbatches(
                        stream, step, 32, 16, pool if overlap else None
                    )
                    wait = 0.0
                    for i in range(32):
                        t = time.monotonic()
                        b = next(batches)
                        wait += time.monotonic() - t
                        x = features(
                            render({k: b[k] for k in ("spc", "rir", "keep_s")})
                        )
                        loss, delta = grad(
                            w, x, b["mpe"], empty, b["lab"], np.float32(1)
                        )
                        if not np.isfinite(float(loss)):
                            raise FloatingPointError(step)
                        h = delta if h is None else add(h, delta)
                    w, mom = apply(w, mom, div(h), np.float32(R.lr_at(PLAN, 1, step)))
                    jax.block_until_ready((w, mom))
                    stats.append(
                        dict(wall_s=time.monotonic() - start, host_wait_s=wait)
                    )
                # Synchronize each boundary independently on the same last microbatch.
                timings = {}

                def timed(name, fn):
                    t = time.monotonic()
                    v = jax.block_until_ready(fn())
                    timings[name] = time.monotonic() - t
                    return v

                args = {k: b[k] for k in ("spc", "rir", "keep_s", "lab", "mpe")}
                dev = timed("h2d", lambda: jax.device_put(args))
                wave = timed(
                    "convolution",
                    lambda: render({k: dev[k] for k in ("spc", "rir", "keep_s")}),
                )
                xx = timed("stft", lambda: features(wave))
                predict = functions(ctx, "reference")[0]
                predict(w, xx, dev["mpe"], empty)[0].block_until_ready()
                timed("forward", lambda: predict(w, xx, dev["mpe"], empty))
                timed(
                    "forward_and_backward",
                    lambda: grad(w, xx, dev["mpe"], empty, dev["lab"], np.float32(1)),
                )
                timed("optimizer", lambda: apply(w, mom, delta, np.float32(1e-4)))
                t = time.monotonic()
                R.tree_save(folder / "timing.npz", (w, mom))
                timings["checkpoint_serialization_and_write"] = time.monotonic() - t
                timings["checkpoint_bytes"] = (folder / "timing.npz").stat().st_size
                t = time.monotonic()
                for idx in range(32):
                    stream.excerpt(idx)
                timings["32_uncached_excerpt_seek_decode_pad_s"] = time.monotonic() - t
                peak = jax.devices()[0].memory_stats()["peak_bytes_in_use"]
                ans[str(overlap)] = dict(
                    updates=stats,
                    rir_read_verify_s=load,
                    last_microbatch=timings,
                    device=measured_gpu(),
                    peak_allocator_bytes=peak,
                    parameter_digest=R.params_digest(w),
                    optimizer_digest=R.params_digest(mom),
                    samples_s=512 / np.median([v["wall_s"] for v in stats[2:]]),
                )
            finally:
                stream.close()
    for key in ("parameter_digest", "optimizer_digest"):
        assert ans["False"][key] == ans["True"][key]
    output.write_text(json.dumps(ans, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with ExitStack() as stack:
        for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
            f = stack.enter_context((R.ART / name).open("rb"))
            fcntl.flock(f, fcntl.LOCK_EX)
        run(a.output)
