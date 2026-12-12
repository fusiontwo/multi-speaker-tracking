"""Controlled CPU validation of the queue, generator, nested bank and optimizer continuation."""

from copy import deepcopy
from pathlib import Path
import tempfile
import sys
import time
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import queue_job as q
import train as t
from plan import BASE, HERE, HISTORY, LOCKS, CELLS, folder, next_chunk, low_information, sha, read, write


def queue_controls(tmp):
    ledger = tmp / q.BOUND
    ledger.mkdir()
    write(ledger / "plan.json", {})
    assert q.p0_receipt("active", tmp, q.BOUND) is None
    assert q.p0_receipt("inactive", tmp, q.BOUND) is None
    wrong = dict.fromkeys(q.EXPECTED, "completed")
    wrong.pop(next(iter(wrong)))
    write(ledger / "summary.json", dict(statuses=wrong))
    assert q.p0_receipt("inactive", tmp, q.BOUND) is None
    ok = dict.fromkeys(q.EXPECTED, "reused")
    write(ledger / "summary.json", dict(statuses=ok))
    assert q.p0_receipt("active", tmp, q.BOUND) is None and q.p0_receipt("inactive", tmp, q.BOUND)
    newer = tmp / "batch-new"
    newer.mkdir()
    write(newer / "plan.json", {})
    assert q.p0_receipt("inactive", tmp, q.BOUND) is None

    class EndWait(Exception):
        pass

    parked = tmp / "queue"
    with (
        patch.object(q, "OUT", parked),
        patch.object(q, "validate"),
        patch.object(q, "admission", return_value=None),
        patch.object(q, "next_chunk", return_value=(8, 12000, "pending")),
        patch.object(q.time, "sleep", side_effect=EndWait),
        patch.object(q, "leases", side_effect=AssertionError("touched leases while P0 active")),
        patch.object(q, "gpu", side_effect=AssertionError("queried GPU while parked")),
    ):
        try:
            q.serve()
        except EndWait:
            pass
        assert read(parked / "status.json")["phase"] == "waiting_for_dicow_p0" and not list(
            (parked / "leases").iterdir()
        )
    for name in LOCKS:
        (tmp / name).touch()
    with (tmp / LOCKS[1]).open("rb") as busy:
        q.fcntl.flock(busy, q.fcntl.LOCK_EX)
        with q.leases(tmp) as ids:
            assert ids is None
    with q.leases(tmp) as ids:
        assert len(ids) == 2
        with q.leases(tmp) as other:
            assert other is None
    metric = {
        s + suffix: dict(acc10=7.0, full_acc10=7.0, classes=2)
        for s in CELLS
        for suffix in ("_correct", "_deranged")
    }
    for k in (8, 16):
        for end in range(12000, k * 12000 + 1, 12000):
            assert next_chunk(tmp)[:2] == (k, end)
            loc = folder(k, end, tmp)
            loc.mkdir(parents=True)
            write(loc / "result.json", dict(K=k, step=end, verified=True, metrics=metric))
        if k == 8:
            assert next_chunk(tmp)[2] == "K16_skipped_registered_futility"
            p = folder(8, 84000, tmp) / "result.json"
            doc = read(p)
            doc["metrics"]["novel_small_correct"]["classes"] = 3
            write(p, doc)
    assert next_chunk(tmp)[2] == "both_complete"


def main():
    started = time.monotonic()
    assert t.jax.default_backend() == "cpu"
    eq = read(BASE / "audit/phasecoder-continuous-rotation/cpu-equivalence.json")
    pool = t.R.load_pool(t.R.train_pool_files(9, 900), threads=1)
    a, b = (t.bank_for(k) for k in (8, 16))
    np.testing.assert_array_equal(a, b[:8])
    for k in (8, 16):
        source = t.Inputs(k)
        for i in range(4):
            dry, _, _, lab = source.batch(pool[:600])
            assert [t.array_hash(dry), t.array_hash(lab)] == [eq["train_batches"][i]["k4"][j] for j in (0, 3)]
        assert source.draws.sum() == 512
    with tempfile.TemporaryDirectory() as p:
        tmp = Path(p)
        queue_controls(tmp)
        scope, state = t.setup()
        source = t.Inputs(8)
        step = scope["step"]

        def update(state, inputs):
            p, s, loss = step(*state, *inputs.batch(pool[:600], 4))
            return (p, s), float(loss)

        state, _ = update(state, source)
        state, _ = update(state, source)
        saved = source.state()
        t.R.tree_save(tmp / "state.npz", state)
        state3, loss = update(state, source)
        fresh = t.Inputs(8)
        fresh.restore(saved)
        resumed, l2 = update(t.R.tree_load(tmp / "state.npz", state), fresh)
        assert (
            t.R.params_digest(resumed) == t.R.params_digest(state3)
            and loss == l2
            and source.state() == fresh.state()
        )
        fixture, arrays = t.cohorts(a, pool[600:], scope["render"])
        m, preds, paired = t.score(state[0], fixture, arrays, scope["predict_both"])
        assert len(m) == 15 and len(paired) == 7
        for key, pred in preds.items():
            truth = arrays["legacy_truth"] if key.startswith("legacy") else arrays["truth"]
            n = len(pred)
            forced, full = pred.T
            good = np.abs((truth - t.R.grids()[0][forced] + 180) % 360 - 180) <= 10
            hits = int((good & (full != 37)).sum())
            assert (
                m[key]["full_hits10"] == hits
                and m[key]["hits10"] == int(good.sum())
                and m[key]["emitted"] + m[key]["abstained"] == n
            )
        old = read(HISTORY)["runs"]["rotation-K8"]["history"][-1]
        mock = dict(
            arbitrary_correct=old,
            arbitrary_deranged=old["permuted_coordinates"],
            legacy_known_correct=dict(acc10=old["train_geometries_acc10"]),
        )
        assert t.prefix_check(8, 12000, mock, old["train_loss"])["passed"]
        assert not t.prefix_check(8, 12000, mock, old["train_loss"] + 0.0001)["passed"]
        # Count a planted abstention as a miss even when its forced bearing is correct.
        z = t.gate._gate3d_azimuth_metrics(np.array([[18, 37], [18, 18]]), np.zeros(2), t.R.grids()[0])
        assert z["hits10"] == 2 and z["full_hits10"] == 1 and z["abstained"] == 1
    write(
        HERE / "cpu-check.json",
        dict(
            passed=True,
            backend="cpu",
            seconds=time.monotonic() - started,
            matched_historical_source_batches_per_K=4,
            nested_arrays=8,
            heldout_worlds=512,
            legacy_known=256,
            scored_cells=len(m),
            paired_differences=len(paired),
            resume_optimizer_and_params_sha256=t.R.params_digest(resumed),
            next_loss_byte_equal=True,
            registered_prefix_metrics_rejection=True,
            waiting_no_lease_or_probe=True,
            temporary_mutex_contention=True,
            futility_and_both_endpoints=True,
            roster_dry_sha256=arrays["dry_sha256"],
        ),
    )


if __name__ == "__main__":
    main()
