"""Execute one registered exposure chunk. queue_job.py owns admission and leases."""

import ast
from copy import deepcopy
import inspect
import os
from pathlib import Path
import sys
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan import BASE, OUT, HISTORY, CHUNK, RADII, CELLS, folder, sha, read, write

sys.path.insert(0, str(BASE / "recipes"))
import phasecoder_1p5m_gates_20261202 as gate

R = gate.R


def nested(name, scope):
    """Compile the registered function body and decorators with its original closure values."""
    nodes = [
        n
        for n in ast.walk(ast.parse(inspect.getsource(gate.cmd_gate3d)))
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    (node,) = nodes
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(gate.__file__), "exec"), scope)


def bank_for(k):
    angles = np.random.default_rng(4242).uniform(0, 2 * np.pi, k)
    angles[0] = 0.3
    a = angles[:, None] + 2 * np.pi * np.arange(4)[None, :] / 4
    return 0.045 * np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=-1)


class Inputs:
    def __init__(self, k):
        self.bank = bank_for(k)
        self.source = np.random.default_rng(1000)
        self.geometry = np.random.default_rng(571)
        self.draws = np.zeros(k, dtype=np.int64)

    def integers(self, k, size):
        index = self.geometry.integers(k, size=size)
        self.draws += np.bincount(index, minlength=k)
        return index

    def batch(self, pool, n=128):
        m = gate._gate3d_microphones(None, n, 4, self.bank, self)
        return gate._gate3d_source_scene(self.source, m, pool, R.grids())[:4]

    def state(self):
        return dict(
            source=self.source.bit_generator.state,
            geometry=self.geometry.bit_generator.state,
            draws=self.draws.tolist(),
        )

    def restore(self, state):
        self.source.bit_generator.state = state["source"]
        self.geometry.bit_generator.state = state["geometry"]
        self.draws[:] = state["draws"]


def setup():
    hp, gd, params, rest, ut = R.build(R.SMALL, seed=0)
    lr = 1e-4
    sched = optax.join_schedules([optax.linear_schedule(0.0, lr, 200), optax.constant_schedule(lr)], [200])
    tx = optax.adamw(sched, **R.CFG["adamw"])
    scope = dict(
        R=R,
        jnp=jnp,
        jax=jax,
        nnx=nnx,
        optax=optax,
        f=jnp.fft.rfftfreq(R.NFFT, 1.0 / R.FS),
        gd=gd,
        rest=rest,
        hp=hp,
        ut=ut,
        tx=tx,
        ms=1.0,
        W3=jnp.asarray([1.0, 1.0, 0.5], jnp.float32),
    )
    for name in ("render", "loss_fn", "step", "predict_both"):
        nested(name, scope)
    return scope, (params, tx.init(params))


def array_hash(x):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def cohorts(bank, pool, render):
    rng = np.random.default_rng(999)
    arb = gate._gate3d_microphones(rng, 512, 4)
    scene = lambda r, m: gate._gate3d_source_scene(r, m, pool, R.grids())
    base = scene(deepcopy(rng), arb)
    archived = BASE / "audit/phasecoder-continuous-rotation"
    assert [array_hash(x) for x in base] == read(archived / "cpu-equivalence.json")["original_random_arrays"]
    known = gate._gate3d_microphones(None, 512, 4, bank, np.random.default_rng(17))
    novel = gate._gate3d_microphones(None, 512, 4, geometry_rng=np.random.default_rng(17), continuous=True)
    assert np.linalg.norm(novel[:, None, 0] - bank[None, :, 0], axis=2).min() > 1e-12
    shapes = {"arbitrary": arb}
    for yaw, m in [("known", known), ("novel", novel)]:
        for spacing, r in RADII.items():
            shapes[f"{yaw}_{spacing}"] = m if r == 0.045 else m * (r / 0.045)
    with np.load(archived / "predictions.npz") as z:
        for key, v in [
            ("arbitrary_mics", arb),
            ("circle_mics", novel),
            ("truth_az", base[4]),
            ("labels", base[3]),
        ]:
            np.testing.assert_array_equal(z[key], v)
        order = z["coordinate_order"]
    result = {}
    arrays = dict(
        labels=base[3], truth=base[4], bank=bank, coordinate_order=order, dry_sha256=array_hash(base[0])
    )
    for key, m in shapes.items():
        dry, d, coords, lab, truth = scene(deepcopy(rng), m)
        for a, b in [(dry, base[0]), (lab, base[3]), (truth, base[4])]:
            np.testing.assert_array_equal(a, b)
        result[key] = (np.asarray(render(dry, d)), coords, truth)
        arrays[key + "_mics"] = m
    m = gate._gate3d_microphones(None, 256, 4, bank, np.random.default_rng(17))
    dry, d, coords, _, truth = scene(np.random.default_rng(7), m)
    result["legacy_known"] = (np.asarray(render(dry, d)), coords, truth)
    arrays["legacy_truth"] = truth
    return result, arrays


def score(params, fixtures, arrays, predict, prefix_only=False):
    metrics = {}
    hits = {}
    preds = {}
    grid = R.grids()[0]
    for key, (wave, coords, truth) in fixtures.items():
        if prefix_only and key not in ("arbitrary", "legacy_known"):
            continue
        n = len(coords)
        for derange in (False,) if key == "legacy_known" else (False, True):
            name = key + ("_deranged" if derange else "_correct")
            geometry = coords[np.arange(n)[:, None], arrays["coordinate_order"]] if derange else coords
            size = 256 if key == "legacy_known" else 128
            pred = np.concatenate(
                [
                    np.asarray(predict(params, wave[i : i + size], geometry[i : i + size]))
                    for i in range(0, n, size)
                ]
            )
            preds[name] = pred
            metrics[name] = dict(
                gate._gate3d_azimuth_metrics(pred, truth, grid),
                classes=int(len(np.unique(pred[:, 0]))),
                full_hist=np.bincount(pred[:, 1], minlength=38).tolist(),
            )
            hits[name] = (np.abs((grid[pred[:, 0]] - truth + 180) % 360 - 180) <= 10) & (
                pred[:, 1] != R.NO_AZ
            )
    paired = {}
    if not prefix_only:

        def pair(left, right):
            a, b = hits[left + "_correct"], hits[right + "_correct"]
            paired[left + "_vs_" + right] = dict(
                gained=int((a & ~b).sum()), lost=int((b & ~a).sum()), n=len(a)
            )

        for spacing in RADII:
            pair("novel_" + spacing, "known_" + spacing)
        for yaw in ("novel", "known"):
            for spacing in ("small", "large"):
                pair(yaw + "_" + spacing, yaw + "_train")
    return metrics, preds, paired


def prefix_check(k, n, metrics, loss):
    rows = read(HISTORY)["runs"][f"rotation-K{k}"]["history"]
    (expected,) = [r for r in rows if r["step"] == n]
    comparisons = []

    def compare(actual, target, tol):
        comparisons.append(
            dict(actual=actual, historical=target, tolerance=tol, passed=bool(abs(actual - target) <= tol))
        )

    for v in ("acc10", "mae", "classes"):
        compare(metrics["arbitrary_correct"][v], expected[v], 0.0001 if v == "mae" else 0)
        if n:
            compare(
                metrics["arbitrary_deranged"][v],
                expected["permuted_coordinates"][v],
                0.0001 if v == "mae" else 0,
            )
    compare(metrics["legacy_known_correct"]["acc10"], expected["train_geometries_acc10"], 0)
    if n:
        compare(loss, expected["train_loss"], 0.00001)
    return dict(
        step=n, expected=expected, comparisons=comparisons, passed=all(r["passed"] for r in comparisons)
    )


def segment(k, end):
    assert jax.default_backend() == "gpu" and R.MIC_LAYOUT == "repeat"
    start = end - CHUNK
    target = folder(k, end)
    target.parent.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".work-{end}-", dir=target.parent))
    begin = time.monotonic()
    inputs = Inputs(k)
    scope, state = setup()
    if start:
        prev = folder(k, start)
        doc = read(prev / "result.json")
        assert doc["verified"] and sha(prev / "state.npz") == doc["state_sha256"]
        state = R.tree_load(prev / "state.npz", state)
        inputs.restore(doc["input_state"])
        assert sum(inputs.draws) == start * 128
    pool = R.load_pool(R.train_pool_files(9, 900))
    assert len(pool) == 900
    fixture, arrays = cohorts(inputs.bank, pool[600:], scope["render"])
    checks = []
    if start == 0:
        metrics, _, _ = score(state[0], fixture, arrays, scope["predict_both"], True)
        checks.append(prefix_check(k, 0, metrics, None))
        write(tmp / "prefix0.json", checks[0])
        if not checks[0]["passed"]:
            raise RuntimeError(f"Step zero differs: {tmp}")
    losses = []
    for t in range(start + 1, end + 1):
        p, s, loss = scope["step"](*state, *map(jnp.asarray, inputs.batch(pool[:600])))
        state = (p, s)
        value = float(loss)
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite loss at {t}")
        if t > end - 1000:
            losses.append(value)
        if t % 1000 == 0:
            print("K", k, "step", t, "loss", value, flush=True)
    trailing = float(np.mean(losses))
    metrics, preds, paired = score(state[0], fixture, arrays, scope["predict_both"])
    if end == CHUNK:
        checks.append(prefix_check(k, end, metrics, trailing))
    write(tmp / "prefix.json", checks)
    if not all(check["passed"] for check in checks):
        raise RuntimeError(f"Historical prefix differs: {tmp}")
    assert sum(inputs.draws) == end * 128
    R.tree_save(tmp / "state.npz", state)
    np.savez_compressed(tmp / "predictions.npz", **arrays, **preds)
    endpoint = {}
    if end == k * CHUNK:
        R.tree_save(tmp / "final-params.npz", state[0])
        endpoint["params_sha256"] = sha(tmp / "final-params.npz")
    write(
        tmp / "result.json",
        dict(
            K=k,
            step=end,
            batch=128,
            verified=True,
            input_state=inputs.state(),
            state_sha256=sha(tmp / "state.npz"),
            predictions_sha256=sha(tmp / "predictions.npz"),
            metrics=metrics,
            paired_hits=paired,
            trailing_loss=trailing,
            backend=jax.default_backend(),
            device=str(jax.devices()[0]),
            worker_seconds=time.monotonic() - begin,
            **endpoint,
        ),
    )
    tmp.rename(target)


if __name__ == "__main__":
    from queue_job import admission, assert_leases

    k, end = map(int, sys.argv[1:])
    assert_leases()
    from plan import next_chunk

    assert admission() and next_chunk()[:2] == (k, end)
    segment(k, end)
