"""Admit a single native CUDA worker after the named reservations have drained."""
from contextlib import contextmanager, ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

AUDIT = c.BASE / "audit"
P0 = "dicow-direct-20261203.service"
INV = "651c6876a2f045e99dd02c224ff6dbbd"
BATCH = c.ART / "outputs/dicow-direct-20261203/batch-nsh5zmsc"
BIND = AUDIT / "dicow-direct-reaudit-20261203/runs" / INV / "binding.json"
PLAN_HASH = "2cea5ee756d019d6d894c917656cc06e9dd8443f2f76cfac52616d6c6cba97ee"
STAGES = {f"{split}/{mode}/{side}" for split in ("libri3-both", "nsf")
          for mode in ("segments", "oracle", "diar") for side in "ab"}
TERMINAL = {"completed", "reused", "failed", "blocked_driver", "deferred"}
# Unit name, receipt, phase field, terminal phases, registered attempt (when provided).
SLOTS = {
    "spatex-fixed4-full-pair-training.service": (
        "spatex-full-pair-training/status.json", "phase", ("complete", "incomplete"), "run-eUXYFuCh"),
    "spatex-fixed4-enrolled-activity-gate3.service": (
        "spatex-full-pair-training/direction/corrected/status.json", "phase", ("complete", "incomplete"), "run-h116Q4mE"),
    "nemo-clean-ami032-repeat.service": (
        "nemo-phase-followup/clean-repeat/status.json", "stage", ("complete", "partial", "failed"), None),
    "phasecoder-rotation-exposure-successor.service": (
        "phasecoder-geometry-followup/exposure/run/status.json", "phase",
        ("both_complete", "K16_skipped_registered_futility", "stopped"), None),
}
UNIT = "lseend-section5-matched-device.service"
REG = c.HERE / "registration.json"


def units():
    names = [P0, *SLOTS]
    proc = subprocess.run(["systemctl", "--user", "show", *names, "-p", "Id", "-p", "LoadState",
                           "-p", "ActiveState", "-p", "InvocationID", "-p", "Result"],
                          capture_output=True, text=True, timeout=10)
    if proc.returncode not in (0, 4):
        raise OSError(f"systemctl show exit {proc.returncode}: {proc.stderr.strip()}")
    rows = [dict(line.split("=", 1) for line in part.splitlines()) for part in proc.stdout.strip().split("\n\n")]
    result = {row["Id"]: row for row in rows}
    if set(result) != set(names) or any(row.get("LoadState") not in {"loaded", "not-found"} for row in rows):
        raise ValueError("incomplete unit snapshot")
    return result


def p0_terminal(batch, binding, final):
    if binding["invocation"] != INV or binding["plan_sha256"] != PLAN_HASH or Path(binding["ledger"]) != batch:
        raise ValueError("DiCoW binding mismatch")
    plan = batch / "plan.json"
    if c.sha(plan) != PLAN_HASH:
        raise ValueError("DiCoW plan mismatch")
    # A later service restart also has priority. Require its producer ledger to drain.
    plans = sorted((p for p in batch.parent.glob("batch-*/plan.json")
                    if p.stat().st_mtime_ns >= plan.stat().st_mtime_ns), key=lambda p:p.stat().st_mtime_ns)
    evidence = {}
    for candidate in plans:
        summary = candidate.parent / "summary.json"
        if summary.exists():
            states = c.read(summary)["statuses"]
            if set(states) == STAGES and set(states.values()) <= TERMINAL:
                evidence[candidate.parent.name] = c.sha(summary)
                continue
        if candidate == plan and final.exists():
            end = c.read(final)
            if (end.get("final") is True and end["invocation"] == INV and Path(end["ledger"]) == batch
                    and set(end["stages"]) == STAGES and all(s["status"] in
                    {"partial", "audit_failed", "verified", "failed", "blocked_driver", "deferred"}
                    for s in end["stages"].values())):
                evidence[candidate.parent.name] = c.sha(final)
                continue
        return None
    return evidence if batch.name in evidence else None


def predecessors():
    states = units()
    blocked, evidence = {}, {}
    for name, row in states.items():
        phase = row["ActiveState"]
        if phase not in {"inactive", "failed"}:
            blocked[name] = phase
            continue
        if name == P0:
            proof = p0_terminal(BATCH, c.read(BIND), BIND.with_name("final.json"))
        else:
            rel, field, finished, attempt = SLOTS[name]
            path = AUDIT / rel
            receipt = c.read(path)
            matched = receipt.get(field) in finished and (attempt is None or receipt.get("attempt") == attempt)
            proof = {"phase": receipt[field], "receipt_sha256": c.sha(path)} if matched else None
        if proof:
            evidence[name] = dict(active_state=phase, receipt=proof)
        else:
            blocked[name] = "awaiting terminal receipt"
    return blocked, evidence


@contextmanager
def leases():
    with ExitStack() as stack:
        fds = []
        for name in c.LOCKS:
            handle = stack.enter_context((c.ART / name).open("rb"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield ()
                return
            fds.append(handle.fileno())
        yield tuple(fds)


def unit_files():
    return [c.HERE / name for name in ("common.py", "prepare.py", "worker.py", "queue_job.py",
                                       "admission_checks.py", UNIT, "inputs.json", "cpu-reference.json")]


def interval_files():
    torch_lib = c.PAIR_PY.parents[1] / "lib/python3.12/site-packages/torch/lib"
    binaries = [torch_lib / f"{name}.so" for name in ("libc10", "libc10_cuda", "libtorch_cpu", "libtorch_cuda")]
    native = sorted((c.TREE / "nnet/conformer").glob("*.py")) + sorted((c.TREE / "nnet/modules").glob("*.py"))
    return binaries + native + [BIND, c.A, c.PRIOR / "summary.json", c.REG / "evaluation.yaml", c.CKPT,
            c.HERE.parent / "PROTOCOL.md", c.HERE.parent.parent / "layers/independent/audit.py",
            AUDIT / "spatex-full-pair-training/submitted",
            AUDIT / "spatex-full-pair-training/direction/corrected/submitted",
            AUDIT / "nemo-phase-followup/clean-repeat/registration.json",
            AUDIT / "phasecoder-geometry-followup/exposure/registration.json"]


def verify_reference():
    old = c.cpu_source()
    cpu = c.read(c.HERE / "cpu-reference.json")
    inputs = c.read(c.HERE / "inputs.json")
    assert cpu["device"] == "cpu" and cpu["worker_sha256"] == c.sha(c.HERE / "worker.py")
    assert cpu["inputs_sha256"] == c.sha(c.HERE / "inputs.json")
    assert cpu["checkpoint_sha256"] == inputs["checkpoint_sha256"] == c.sha(c.CKPT)
    assert inputs["official_cpu_receipt_sha256"] == cpu["cpu_source_sha256"] == c.sha(c.A)
    # Use the original spelling of the venv path so Python and Torch report identical module locations.
    assert Path(cpu["runtime"]["executable"]).parent.resolve() == c.PAIR_PY.parent
    assert set(cpu["records"]) == set(inputs["records"]) == set(c.MEETINGS)
    for uid in c.MEETINGS:
        original = old["records"][uid]
        row = cpu["records"][uid]
        assert set(row) == {*c.STAGES, "decoder"} and row["decoder"]["shape"] == [1000, 5]
        digests = dict(block2=original["block3"]["input_sha256"], window=original["decoder"]["feature_sha256"],
                       labels=original["capture"]["labels_sha256"])
        for key, digest in digests.items():
            source = inputs["records"][uid][key]
            assert source["raw_sha256"] == digest and c.sha(c.arraypath(uid, key)) == source["npy_sha256"]
        for key, metrics in row.items():
            assert c.sha(c.arraypath(uid, "cpu-" + key)) == metrics["npy_sha256"]
        assert c.sha(Path(original["decoder"]["archived_path"])) == original["decoder"]["archived_sha256"]
    return cpu


def register():
    states = units()
    assert states[P0]["InvocationID"] == INV and all(r["ActiveState"] == "active" for r in states.values())
    binding = c.read(BIND)
    assert binding["invocation"] == INV and Path(binding["ledger"]) == BATCH
    assert binding["plan_sha256"] == c.sha(BATCH / "plan.json") == PLAN_HASH
    cpu = verify_reference()
    c.publish(REG, dict(utc=c.now(), predecessor_units=states, p0_ledger=str(BATCH), p0_plan_sha256=PLAN_HASH,
              p1_receipts={name:dict(path=str(AUDIT/rel), phase_field=field, terminal=terminal, attempt=attempt)
                           for name, (rel, field, terminal, attempt) in SLOTS.items()},
              sha256={str(p):c.sha(p) for p in unit_files() + interval_files()},
              payload_directory=str(c.PAYLOAD), device_dispatch_limit=1, recordings=c.MEETINGS, sublayers=c.STAGES,
              decoder_frames=1000, decoder_heads=5, fold_frames=300, runtime=cpu["runtime"],
              locks=c.LOCKS, cuda_device=0, worker_timeout_seconds=300))


def verify():
    reg = c.read(REG)
    assert set(reg["sha256"]) == {str(p) for p in unit_files() + interval_files()}
    for path, digest in reg["sha256"].items():
        if c.sha(Path(path)) != digest:
            raise ValueError(f"registered file changed: {path}")
    return verify_reference()


def gpu_pids():
    return subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], timeout=10, text=True).strip().splitlines()


def step(deps, acquire, check, occupancy, dispatch):
    blocked, evidence = deps()
    if blocked:
        return "waiting_predecessors", blocked
    with acquire() as fds:
        if not fds:
            return "waiting_leases", list(c.LOCKS)
        blocked, current = deps()
        if blocked or current != evidence:
            return "predecessors_changed", blocked
        reference = check()
        blocked, current = deps()
        if blocked or current != evidence:
            return "predecessors_changed", blocked
        busy = occupancy()
        if busy:
            return "waiting_gpu_owner", busy
        blocked, current = deps()
        if blocked or current != evidence:
            return "predecessors_changed", blocked
        dispatch(fds, evidence, reference)
        return "terminal", {}


def finish(phase, **details):
    outcome = dict(utc=c.now(), phase=phase, **details)
    c.publish(c.HERE / "outcome.json", outcome)
    c.publish(c.HERE / "status.json", dict(utc=outcome["utc"], phase=phase, outcome="outcome.json"), replace=True)


def verify_result():
    path = c.HERE / "result.json"
    row = c.read(path)
    ref = c.read(c.HERE / "cpu-reference.json")
    assert row["device"] == "cuda" and row["runtime"] == ref["runtime"]
    assert row["cpu_reference_sha256"] == c.sha(c.HERE / "cpu-reference.json")
    assert all(row[k] == ref[k] for k in ("checkpoint_sha256", "inputs_sha256", "worker_sha256", "cpu_source_sha256"))
    assert set(row["records"]) == set(c.MEETINGS)
    for uid, record in row["records"].items():
        assert set(record) == {*c.STAGES, "decoder"}
        assert all(item["shape"] == ref["records"][uid][key]["shape"] for key, item in record.items())
        assert record["decoder"]["device_difference"]["decisions"] == 5000
        assert record["decoder"]["npy_sha256"] == c.sha(c.HERE / f"{uid}.gpu-logits.npy")
    finish("complete", result_sha256=c.sha(path), claim_sha256=c.sha(c.HERE / "claim.json"))


def recovery(root):
    if (root / "outcome.json").is_file():
        return "finished"
    if (root / "claim.json").is_file():
        return "validate_result" if (root / "result.json").is_file() else "interrupted"
    return "wait"


def dispatch(fds, predecessors, ref):
    invocation = os.environ["INVOCATION_ID"]
    cmd = [ref["runtime"]["executable"], "-IB", str(c.HERE / "worker.py"), "cuda"]
    claim = dict(utc=c.now(), invocation=invocation, queue_pid=os.getpid(), predecessors=predecessors,
                 registration_sha256=c.sha(REG), locks=c.LOCKS, compute_pids=[], command=cmd)
    c.publish(c.HERE / "claim.json", claim)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LSEEND_LEASES=",".join(map(str, fds)))
    try:
        with (c.HERE / "worker.log").open("x") as log:
            proc = subprocess.run(cmd, pass_fds=fds, env=env, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, timeout=300)
        if proc.returncode == 0:
            verify_result()
            return
        tail = (c.HERE / "worker.log").read_text(errors="replace")[-4000:]
        diagnostics = ("no kernel image is available", "not compiled with CUDA enabled",
                       "driver version is insufficient", "not compatible with the current PyTorch installation")
        phase = "runtime_incompatible" if any(s.lower() in tail.lower() for s in diagnostics) else "worker_failed"
        finish(phase, exit_code=proc.returncode, diagnostic=tail)
    except Exception as exc:
        finish("measurement_incomplete", reason=repr(exc))


def serve():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    group = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    assert Path(group).name == UNIT and os.environ["INVOCATION_ID"]
    previous = None
    while True:
        state = recovery(c.HERE)
        if state == "finished":
            return
        if state == "interrupted":
            finish("interrupted_after_claim", claim_sha256=c.sha(c.HERE / "claim.json"))
            return
        if state == "validate_result":
            try:
                verify_result()
            except Exception as exc:
                finish("invalid_result", reason=repr(exc))
            return
        try:
            state, details = step(predecessors, leases, verify, gpu_pids, dispatch)
        except (ValueError, AssertionError, FileNotFoundError, KeyError) as exc:
            state, details = "blocked_evidence", repr(exc)
        except (OSError, subprocess.SubprocessError) as exc:
            state, details = "blocked_admission", repr(exc)
        if state == "terminal":
            return
        if (state, details) != previous:
            c.publish(c.HERE / "status.json", dict(utc=c.now(), phase=state, details=details,
                      invocation=os.environ["INVOCATION_ID"], pid=os.getpid(), claim_exists=False), replace=True)
            previous = (state, details)
        time.sleep(30)


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        register()
    elif sys.argv[1:] == ["serve"]:
        serve()
    else:
        raise SystemExit("expected register or serve")
