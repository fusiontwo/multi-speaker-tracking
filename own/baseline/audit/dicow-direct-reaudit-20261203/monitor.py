"""Follow only the bound producer invocation; publish immutable reports in its run directory."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore as audit

HERE = audit.HERE
UNIT = "dicow-direct-20261203.service"
INVOCATION = "c76c917f02c94129bee886b4e68bac43"
LEDGER = audit.WORK / "batch-f1h7_mp0"
RUN = HERE / "runs" / INVOCATION
# This identity also works after systemd collects the transient service.
PID = 3168977
START_TICKS = 19079706
STAGES = [f"{split}/{mode}/{side}" for split in ("libri3-both","nsf")
          for mode in ("segments","oracle","diar") for side in "ab"]
SUCCESS = {"completed","reused"}
FAILURE = {"failed","blocked_driver","deferred"}


def now():
    return datetime.now(timezone.utc).isoformat()


def producer_alive():
    try:
        fields = Path(f"/proc/{PID}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0] not in ("Z","X") and int(fields[19]) == START_TICKS
    except (FileNotFoundError, ProcessLookupError):
        return False


def source_unit():
    result = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ActiveState", "-p", "InvocationID",
                             "-p", "MainPID", "-p", "ControlGroup", "-p", "Result", "-p", "ExecMainStatus"],
                            capture_output=True, text=True, timeout=15)
    return dict(line.split("=",1) for line in result.stdout.splitlines() if "=" in line)


def read_events(ledger):
    by_stage = {}
    issues = []
    with (ledger / "events.jsonl").open("rb") as f:
        for number, line in enumerate(f, 1):
            if not line.endswith(b"\n"):
                issues.append(f"unfinished event on line {number}")
                break
            try:
                event = json.loads(line)
                label, state = event["stage"], event["status"]
                if label not in STAGES or state not in SUCCESS | FAILURE | {"started","telemetry"}:
                    raise ValueError(f"unknown stage or state: {label} {state}")
                history = by_stage.setdefault(label, {})
                if state == "telemetry":
                    continue
                if history.get("status") in SUCCESS | FAILURE:
                    raise ValueError(f"event after terminal state: {label}")
                history.update(event)
            except (ValueError, KeyError, TypeError) as exc:
                issues.append(f"invalid event line {number}: {exc}")
    return by_stage, issues


def stage_file(run, label):
    return run / ("-".join(label.split("/")) + ".json")


def validate_stage(run, label, attempt):
    split, stage, side = label.split("/")
    out = stage_file(run, label)
    cmd = [sys.executable, "-I", "-B", str(HERE/"rescore.py"), "--stage", split, stage, side,
           "--attempt", attempt, "--out", str(out)]
    if stage == "diar":
        cmd.extend(["--driver-audit", str(stage_file(run, f"{split}/segments/{side}"))])
    with tempfile.TemporaryFile(dir=run) as trace:
        proc = subprocess.run(cmd, stdout=trace, stderr=trace, stdin=subprocess.DEVNULL)
        if proc.returncode:
            trace.seek(max(0, trace.tell() - 2400))
            raise ValueError(f"scorer exit {proc.returncode}: {trace.read().decode(errors='replace').strip()}")
    full = json.loads(out.read_bytes())
    summary = {k:full[k] for k in ("receipt","receipt_sha256","segments","counts","sessions","tcpWER_percent",
                                    "within_tolerance","absolute_difference_pp") if k in full}
    return dict(status="verified", evidence=out.name, evidence_sha256=audit.sha(out), **summary)


def evaluate(run, events, completed, final, validate):
    stages = {}
    for label in STAGES:
        event = events.get(label, {})
        state = event.get("status")
        outcome = dict(producer_status=state or "unreported", attempt=event.get("attempt"))
        if state in SUCCESS:
            if label not in completed:
                try:
                    completed[label] = validate(run, label, event["attempt"])
                except Exception as exc:
                    completed[label] = dict(status="audit_failed", reason=str(exc))
            outcome.update(completed[label])
        elif state in FAILURE:
            outcome.update(status=state, reason=event.get("reason", "producer reported " + state))
        elif final:
            outcome.update(status="partial", reason="producer ended before publishing a terminal stage event")
            if state == "started" and outcome["attempt"]:
                outcome["unconfirmed_receipt_present"] = (Path(outcome["attempt"]) / "result.json").is_file()
        else:
            outcome["status"] = "running" if state == "started" else "pending"
        stages[label] = outcome
    return stages


def pair_status(sides, final):
    states = {item["status"] for item in sides.values()}
    if states == {"verified"}:
        return "both_verified"
    if states & {"failed", "audit_failed"}:
        return "failed"
    if final or states & {"verified","blocked_driver","deferred"}:
        return "partial"
    return "pending"


def report(run, stages, papers, final):
    conditions = {}
    for (split, mode), paper in papers.items():
        sides = {s:stages[f"{split}/{mode}/{s}"] for s in "ab"}
        row = dict(**paper, split=split, mode=mode, status=pair_status(sides, final), sides=sides)
        if mode == "diar":
            row["drivers"] = {s:stages[f"{split}/segments/{s}"] for s in "ab"}
        if row["status"] == "both_verified":
            row["both_within_tolerance"] = all(r["within_tolerance"] for r in sides.values())
            row["absolute_ab_difference_pp"] = abs(sides["a"]["tcpWER_percent"] - sides["b"]["tcpWER_percent"])
            sessions = [json.loads((run / sides[s]["evidence"]).read_bytes())["per_session"] for s in "ab"]
            a, b = sessions
            audit.require(a.keys() == b.keys(), "verified A/B rosters differ")
            row["ab_differing_sessions"] = {k:sum(a[s][k] != b[s][k] for s in a)
                                            for k in ("ref_sha256","hyp_sha256",*audit.COUNTS)}
        conditions[paper["condition_id"]] = row
    return conditions


def finish_metadata(ledger, events):
    path = ledger / "summary.json"
    if not path.exists():
        return dict(status="missing", path=str(path))
    try:
        summary = json.loads(path.read_bytes())
        expected = {k:v.get("status") for k,v in events.items()}
        matches = set(expected) == set(STAGES) and summary["statuses"] == expected
        return dict(status="matched" if matches else "disagreement", path=str(path),
                    sha256=audit.sha(path), producer_statuses=summary["statuses"])
    except (OSError, ValueError, KeyError) as exc:
        return dict(status="invalid", reason=str(exc), path=str(path))


def follow(run, ledger, papers, alive, validate=validate_stage, pause=time.sleep):
    completed = {}
    previous = None
    counter = 0
    while True:
        # Test identity before the read: after exit this is a final, drained journal.
        final = not alive()
        try:
            events, issues = read_events(ledger)
        except OSError as exc:
            events, issues = {}, [str(exc)]
        stages = evaluate(run, events, completed, final, validate)
        state = (stages, issues, final)
        if state != previous:
            conditions = report(run, stages, papers, final)
            data = dict(utc=now(), producer=UNIT, invocation=INVOCATION, ledger=str(ledger), final=final,
                        stages=stages, conditions=conditions, ledger_issues=issues)
            if final:
                data["producer_summary"] = finish_metadata(ledger, events)
                data["all_stages_verified"] = all(r["status"] == "verified" for r in stages.values())
                data["audit_complete"] = (data["all_stages_verified"] and not issues
                                          and data["producer_summary"]["status"] == "matched")
            name = "final.json" if final else f"report-{counter:03}.json"
            audit.publish(run/name, data)
            print(f"{data['utc']} {run/name}", flush=True)
            previous = state
            counter += 1
        if final:
            return data
        pause(20)


def main():
    audit.require(not os.environ.get("CUDA_VISIBLE_DEVICES"), "must hide GPUs")
    env = audit.scorer_env()
    unit = source_unit()
    if producer_alive():
        audit.require(unit.get("InvocationID") == INVOCATION and unit.get("MainPID") == str(PID),
                      "live producer identity differs from bound invocation")
    plan = json.loads((LEDGER/"plan.json").read_bytes())
    audit.require(Path(plan["cgroup"]).name == UNIT, "producer ledger cgroup")
    papers = {key:audit.target(*key) for key in audit.IDS if key[0] != "libri3-clean"}
    RUN.parent.mkdir(exist_ok=True)
    RUN.mkdir()  # Exclusive even if the unit is started a second time.
    audit.publish(RUN/"binding.json", dict(utc=now(), source_unit=unit, invocation=INVOCATION,
                  producer_pid=PID, proc_start_ticks=START_TICKS, ledger=str(LEDGER), plan_sha256=audit.sha(LEDGER/"plan.json"),
                  scorer=env, monitor_sha256=audit.sha(Path(__file__)), preflight_sha256=audit.VALIDATION_HASH))
    follow(RUN, LEDGER, papers, producer_alive)


if __name__ == "__main__":
    main()
