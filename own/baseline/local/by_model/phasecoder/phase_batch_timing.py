"""Measure synchronized batch-512 costs using the actual clean and noisy training stream."""

from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import R, RUN, resources
from phase_pipeline_stream import Stream
from phase_pipeline_train import PLAN, ROOT, measured_gpu
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp
import numpy as np


def run():
    resources("gpu", start=True)
    assert jax.default_backend() == "gpu"
    hp, g, initial, r, u = ctx = public()
    _, grad, apply, tx = functions(ctx, "reference")
    render = R.make_fns(g, r, hp, u)["wave"]
    feature = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
    add = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b))
    divide = jax.jit(lambda a: jax.tree.map(lambda v: v / 32, a))
    empty = jnp.zeros((16, 1))
    rows = {}
    cached = ROOT / "clean/rir-slot-0"
    block = json.loads((cached / "rir-cache.json").read_text())["block"]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for p in cached.iterdir():
            if p.is_file():
                shutil.copyfile(p, folder / p.name)
        for noisy in (False, True):
            p = initial
            mom = tx.init(initial)
            stream = Stream(folder, noisy)
            try:
                start = time.perf_counter()
                stream.prepare(block * 32)
                load_seconds = time.perf_counter() - start
                samples = []
                checkpoint_bytes = 0
                for repeat in range(4):
                    resources("gpu")
                    times = dict(loader=0.0, convolution=0.0, features=0.0, gradient_accumulation=0.0)
                    begin = time.perf_counter()
                    h = None
                    step = 32 * block + repeat
                    for i in range(32):
                        tic = time.perf_counter()
                        b = stream.batch(step, i, 16)
                        times["loader"] += time.perf_counter() - tic
                        tic = time.perf_counter()
                        keys = ("spc", "rir", "keep_s", "dsp", "drir", "keep_d", "snr")
                        w = render({k: b[k] for k in keys if k in b})
                        jax.block_until_ready(w)
                        times["convolution"] += time.perf_counter() - tic
                        tic = time.perf_counter()
                        x = feature(w)
                        jax.block_until_ready(x)
                        times["features"] += time.perf_counter() - tic
                        tic = time.perf_counter()
                        loss, update = grad(p, x, b["mpe"], empty, b["lab"], np.float32(1))
                        h = update if h is None else add(h, update)
                        jax.block_until_ready((loss, h))
                        times["gradient_accumulation"] += time.perf_counter() - tic
                    tic = time.perf_counter()
                    p, mom = apply(p, mom, divide(h), np.float32(R.lr_at(PLAN, 2 if noisy else 1, step)))
                    jax.block_until_ready(p)
                    times["adam"] = time.perf_counter() - tic
                    times["total"] = time.perf_counter() - begin
                    if repeat:
                        samples.append(times)
                tic = time.perf_counter()
                checkpoint = folder / "timing-state.npz"
                R.tree_save(checkpoint, (p, mom, np.int32(step + 1)))
                duration = time.perf_counter() - tic
                checkpoint_bytes = checkpoint.stat().st_size
                rows["noisy" if noisy else "clean"] = dict(
                    cached_rir_block=block,
                    verified_rir_load_seconds=load_seconds,
                    component_seconds=samples,
                    checkpoint_seconds=duration,
                    checkpoint_bytes=checkpoint_bytes,
                    device=measured_gpu(),
                    peak_device_bytes=jax.devices()[0].memory_stats()["peak_bytes_in_use"],
                )
            finally:
                stream.close()
    R.write_json(
        RUN / "batch512-components.json",
        dict(
            batch=512,
            micro=16,
            warmup_updates_excluded=1,
            scope="32 microbatches per update with synchronized component boundaries; cached calibrated RIR; fresh decoder/slot assembly. Independent timing weights discarded.",
            rows=rows,
        ),
    )


if __name__ == "__main__":
    with ExitStack() as stack:
        for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
            f = stack.enter_context((R.ART / name).open("rb"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
