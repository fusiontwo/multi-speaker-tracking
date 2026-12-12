"""Compare blocked and interleaved presentation of the same 65,536 paper-path examples."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import R, RUN, resources
from phase_pipeline_stream import NROOMS, SNIPPETS, SEED, Stream
from phase_pipeline_subset import make_bank, score
from phase_pipeline_train import PLAN, independent_rooms
from phase_reference import public
from phase_scratch import functions

OUT = RUN / "scene-order"


def replay(info, features, render):
    """Deduplicate exact (scene slot, speech gate) keys while retaining every requested example."""
    pieces = []
    cache = Path(info["cache"])
    render_keys = ("spc", "rir", "keep_s")
    for block in range(info["start"] // 32, info["end"] // 32):
        resources("cpu")
        directory = cache / f"block-{block}"
        directory.mkdir(exist_ok=True, parents=True)
        stream = Stream(directory)
        seen = {}
        try:
            stream.prepare(block * 32)
            assert json.loads((directory / "rir-cache.json").read_bytes()) == info["blocks"][str(block)]
            choices = {}
            for c, bank in stream.bank.items():
                rows = bank.shards[0]["room"]
                ids = 2 * rows + np.arange(len(rows)) % 2
                slots = (ids[:, None] + 2 * NROOMS * np.arange(3)).ravel()
                choices[c] = slots[slots < SNIPPETS]
            for step in range(block * 32, (block + 1) * 32):
                for micro in range(32):
                    rng = np.random.default_rng([SEED, step, micro, 0])
                    c = int(rng.integers(3, 9))
                    slots = rng.choice(choices[c], size=16)
                    b = stream.batch(step, micro, 16)
                    ids = 2 * b["room_id"] + b["entry_index"] % 2
                    np.testing.assert_array_equal(ids, slots % (2 * NROOMS))
                    keys = list(zip(slots, b["keep_s"], strict=True))
                    missing = [i for i, key in enumerate(keys) if key not in seen]
                    if missing:
                        w = render({k: b[k] for k in render_keys})
                        x = np.asarray(features(w))
                        for i in missing:
                            seen[keys[i]] = x[i].copy(), b["mpe"][i].copy(), b["lab"][i].copy()
                    entries = [seen[k] for k in keys]
                    np.testing.assert_array_equal(np.stack([e[2] for e in entries]), b["lab"])
                    pieces.append(entries)
        finally:
            stream.close()
    return pieces


def run():
    resources("cpu")
    info = json.loads((OUT / "inputs.json").read_bytes())
    hp, g, w, rest, u = ctx = public()
    pred, grad, apply, tx = functions(ctx, "reference")
    src = OUT / "parent.npz"
    if not src.exists():
        shutil.copyfile(Path(info["cache"]) / "parent.npz", src)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == info["parent_sha256"]
    rb = np.zeros((2 * NROOMS + 7) // 8, "u1")
    sb = np.zeros((SNIPPETS + 7) // 8, "u1")
    w, mom, n, _, _, _ = R.tree_load(src, (w, tx.init(w), np.int32(0), rb, sb, np.float32(0)))
    assert int(n) == info["start"]
    features = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
    render = R.make_fns(g, rest, hp, u)["wave"]
    pieces = replay(info, features, render)
    size = len(pieces)
    assert size == 4096
    orders = dict(
        blocked=np.arange(size).reshape(128, 32),
        interleaved=np.arange(size).reshape(4, 1024).T.reshape(128, 32),
    )
    np.testing.assert_array_equal(np.sort(orders["interleaved"], axis=None), np.arange(size))
    banks, _ = make_bank()
    banks = {k: banks[k] for k in ("train", "utterance", "array", "new_room")}
    banks.update(independent_rooms(render))
    panels = {}
    for k, (waves, mics, y, t) in banks.items():
        x = np.concatenate([np.asarray(features(q)) for q in np.split(waves, 4)])
        panels[k] = (x, R.mpe_batch(mics).astype("f4"), y, t)
    del banks
    empty = jnp.zeros((16, 1))
    add = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b))
    scale = jax.jit(lambda a: jax.tree.map(lambda v: v / 32, a))

    def measure(weights):
        result = {}
        for k, (x, m, y, t) in panels.items():
            p = [pred(weights, xx, mm, empty) for xx, mm in zip(np.split(x, 4), np.split(m, 4))]
            logits = list(map(np.concatenate, zip(*p)))
            active = y[:, 0] != 37
            row = score([z[active] for z in logits], y[active], t[active])
            row.update(
                active=int(active.sum()),
                negatives=int((~active).sum()),
                false_active=int(((logits[0].argmax(1) != 37) & ~active).sum()),
            )
            result[k] = row
        return result

    for name, order in orders.items():
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        weights, moments, step = w, mom, 0
        state = folder / "resume.npz"
        if state.exists():
            weights, moments, n = R.tree_load(state, (w, mom, np.int32(0)))
            step = int(n)
        if not step:
            R.write_json(folder / "step-000.json", dict(offset=0, panels=measure(weights)))
        start = time.monotonic()
        while step < 128:
            if step % 8 == 0:
                resources("cpu")
            summed = None
            for idx in order[step]:
                x, m, y = map(np.stack, zip(*pieces[idx]))
                loss, h = grad(weights, x, m, empty, y, np.float32(1))
                summed = h if summed is None else add(summed, h)
            if not np.isfinite(float(loss)):
                raise ValueError("Nonfinite gradient objective")
            lr = R.lr_at(PLAN, 1, info["start"] + step)
            weights, moments = apply(weights, moments, scale(summed), np.float32(lr))
            step += 1
            if step % 32 == 0:
                R.tree_save(state, (weights, moments, np.int32(step)))
                R.write_json(
                    folder / f"step-{step:03}.json",
                    dict(
                        offset=step,
                        absolute=info["start"] + step,
                        lr=lr,
                        process_elapsed_seconds=time.monotonic() - start,
                        panels=measure(weights),
                    ),
                )
                print(name, step, flush=True)


if __name__ == "__main__":
    run()
