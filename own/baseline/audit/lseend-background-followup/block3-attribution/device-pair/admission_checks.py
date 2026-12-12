"""Exercise admission and interrupted-claim behavior with local synthetic receipts only."""
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import queue_job as q
import common as c


def simulate(snapshots, fds=(80, 81), owners=()):
    calls = []
    sequence = iter(snapshots)
    def deps():
        calls.append("dependencies")
        return next(sequence)
    @contextmanager
    def leases():
        calls.append("lock")
        yield fds
        calls.append("unlock")
    def verify():
        calls.append("verify")
        return "CPU"
    def occupancy():
        calls.append("device_query")
        return owners
    def launch(seen_fds, evidence, ref):
        assert seen_fds == fds and evidence == {"previous": "terminal"} and ref == "CPU"
        calls.append("dispatch")
    phase, _ = q.step(deps, leases, verify, occupancy, launch)
    return phase, calls


def run():
    cases = {}
    ready = ({}, {"previous": "terminal"})
    for name in (q.P0, *q.SLOTS):
        phase, trace = simulate([({name: "active"}, {})])
        assert phase == "waiting_predecessors" and trace == ["dependencies"]
        cases[name] = trace
    for at in (1, 2, 3):
        phase, trace = simulate([ready] * at + [({q.P0: "active"}, {})])
        assert phase == "predecessors_changed" and "dispatch" not in trace
        assert ("device_query" in trace) == (at == 3)
        cases[f"restart_at_recheck_{at}"] = trace
    phase, trace = simulate([ready], fds=())
    assert phase == "waiting_leases" and "device_query" not in trace
    cases["lease_unavailable"] = trace
    phase, trace = simulate([ready] * 3, owners=["123"])
    assert phase == "waiting_gpu_owner" and "dispatch" not in trace
    cases["occupied"] = trace
    phase, trace = simulate([ready] * 4)
    assert phase == "terminal" and trace.count("dispatch") == 1 and trace[-1] == "unlock"
    cases["admitted"] = trace
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        batch = root / "batch-current"
        batch.mkdir()
        c.publish(batch / "plan.json", {"test": 1})
        digest = c.sha(batch / "plan.json")
        binding = dict(ledger=str(batch), plan_sha256=digest, invocation=q.INV)
        final = root / "final.json"
        with patch.object(q, "PLAN_HASH", digest):
            def p0():
                return q.p0_terminal(batch, binding, final)
            assert p0() is None
            states = dict.fromkeys(q.STAGES, "completed")
            c.publish(batch / "summary.json", {"statuses":dict(list(states.items())[1:])})
            assert p0() is None
            states[next(iter(states))] = "deferred"
            c.publish(batch / "summary.json", {"statuses":states}, replace=True)
            assert p0() == {batch.name:c.sha(batch/"summary.json")}
            (batch/"summary.json").unlink()
            end = dict(invocation="other", ledger=str(batch), final=True,
                       stages={k:{"status":"partial"} for k in q.STAGES})
            c.publish(final, end)
            assert p0() is None
            c.publish(final, dict(end, invocation=q.INV), replace=True)
            assert p0() == {batch.name:c.sha(final)}
            later = root / "batch-next"
            later.mkdir()
            c.publish(later / "plan.json", {"next":1})
            assert p0() is None
        assert q.recovery(root) == "wait"
        c.publish(root/"claim.json", {})
        assert q.recovery(root) == "interrupted"
        c.publish(root/"result.json", {})
        assert q.recovery(root) == "validate_result"
        c.publish(root/"outcome.json", {})
        assert q.recovery(root) == "finished"
    return dict(utc=c.now(), mocked_admission_traces=cases, p0_terminal_receipt_cases=6,
                restart_states=["wait","interrupted","validate_result","finished"],
                access="simulated locks, device query and dispatch")


if __name__ == "__main__":
    c.publish(c.HERE / "admission-checks.json", run())
