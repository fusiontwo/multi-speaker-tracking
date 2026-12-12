"""Run the frozen matched-device measurement after verifying two reservations ended at reboot."""
import json
import os
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
frozen = here.parent / "lseend-background-followup/block3-attribution/device-pair"
sys.path.insert(0, str(frozen))
import queue_job as queue

units = ("nemo-clean-ami032-repeat.service", "phasecoder-rotation-exposure-successor.service")


def predecessors():
    blocked, evidence = queue.predecessors()
    current_boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip().replace("-", "")
    registration = queue.c.read(queue.REG)
    for unit in units:
        if blocked.get(unit) != "awaiting terminal receipt":
            continue
        invocation = registration["predecessor_units"][unit]["InvocationID"]
        command = ["journalctl", "--user", "--no-pager", "-o", "json", f"USER_UNIT={unit}",
                   f"USER_INVOCATION_ID={invocation}"]
        history = [json.loads(line) for line in subprocess.check_output(command, text=True).splitlines()]
        starts = [r for r in history if r["MESSAGE"].startswith("Started ")]
        if len(starts) != 1 or starts[0]["_BOOT_ID"] == current_boot:
            continue
        record = registration["p1_receipts"][unit]
        path = Path(record["path"])
        last = queue.c.read(path)
        if last[record["phase_field"]] not in ("waiting", "waiting_for_dicow_p0"):
            continue
        del blocked[unit]
        evidence[unit] = dict(phase="interrupted_at_previous_boot", invocation=invocation,
                              previous_boot=starts[0]["_BOOT_ID"], current_boot=current_boot,
                              previous_receipt=queue.c.sha(path), last_status=last[record["phase_field"]])
    return blocked, evidence


def start():
    # The old service treats a live claim by another PID as an interrupted claim.
    # Stop that idle supervisor while this admitted unit owns the same one-shot measurement.
    recovery = queue.recovery(frozen)
    if recovery == "finished":
        assert queue.c.read(frozen/"outcome.json")["phase"] == "complete"
        return
    if recovery == "validate_result":
        queue.verify_result()
        return
    if recovery != "wait":
        raise RuntimeError("The original device dispatch was already claimed")
    blocked, _ = predecessors()
    if blocked:
        raise RuntimeError(str(blocked))
    assert "baseline-dec05-lseenddev.service" in Path("/proc/self/cgroup").read_text()
    if subprocess.run(["systemctl","--user","is-active","--quiet",queue.UNIT]).returncode == 0:
        assert queue.c.read(frozen/"status.json")["phase"] == "waiting_predecessors"
        subprocess.run(["systemctl","--user","stop",queue.UNIT],check=True)
    state, details = queue.step(predecessors,queue.leases,queue.verify,queue.gpu_pids,queue.dispatch)
    if state != "terminal":
        raise RuntimeError(str((state,details)))
    assert queue.c.read(frozen/"outcome.json")["phase"] == "complete"


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        print(json.dumps(predecessors(),indent=2))
    else:
        start()
