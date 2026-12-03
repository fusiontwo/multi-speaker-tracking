"""Audit the socket-path retry using the original independent verifier and report format."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monitor as m
import rescore as a

OLD = m.INVOCATION
OLD_RUN = m.HERE/"runs"/OLD
OLD_LEDGER = m.LEDGER
OLD_BATCH = a.BATCH_HASH
OLD_FINAL_SHA = "bd38dc1646b5b29c0d82399a14570c9b22393016cf721e5c71fb021053c66524"
NEW = "651c6876a2f045e99dd02c224ff6dbbd"
RUN = m.HERE/"runs"/NEW
LEDGER = a.WORK/"batch-nsh5zmsc"
BATCH = m.HERE.parent/"dicow-direct-20261203/batch.py"
NEW_BATCH = "5a71f81fef7134a26b96107caffd5f419097af6a3d631476d4450c07ce9fc465"
PLAN_SHA = "2cea5ee756d019d6d894c917656cc06e9dd8443f2f76cfac52616d6c6cba97ee"
PID, TICKS = 3203024, 19371295
BOOT = "9161432d6e3a44c5a6f8a11452601369"
OLD_ATTEMPT = a.WORK/"a/libri3-both/oracle-1"
DRIVERS = {"libri3-both/segments/a","libri3-both/segments/b"}


def read(path):
    return json.loads(path.read_bytes())


def pinned_json(path, expected):
    data = path.read_bytes()
    a.require(a.digest(data) == expected, f"SHA-256 mismatch: {path}")
    return json.loads(data)


def proc_live():
    try:
        fields = Path(f"/proc/{PID}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0] not in ("Z","X") and int(fields[19]) == TICKS
    except (FileNotFoundError, ProcessLookupError):
        return False


def events_for(ledger, label):
    with (ledger/"events.jsonl").open("rb") as f:
        rows = [json.loads(line) for line in f if line.endswith(b"\n")]
    return [r for r in rows if r["stage"] == label]


def source_driver(label, attempt):
    a.require(label in DRIVERS, "reuse outside the two archived drivers")
    prior = pinned_json(OLD_RUN/"final.json", OLD_FINAL_SHA)
    archived = prior["stages"][label]
    prior_event, = [r for r in events_for(OLD_LEDGER, label) if r["status"] == "completed"]
    a.require(prior["invocation"] == OLD and prior["ledger"] == str(OLD_LEDGER)
              and archived["status"] == "verified" and prior_event["attempt"] == archived["attempt"] == str(attempt),
              "driver source invocation/stage/attempt")
    original = OLD_RUN/archived["evidence"]
    proof = pinned_json(original, archived["evidence_sha256"])
    old_source = OLD_LEDGER/"producer-at-start.py"
    a.require(a.sha(old_source) == OLD_BATCH == proof["identity"]["batch_sha256"], "driver producer SHA")
    receipt = attempt/"result.json"
    a.require(str(receipt) == proof["receipt"] and a.sha(receipt) == archived["receipt_sha256"] == proof["receipt_sha256"],
              "prior driver receipt SHA")
    return proof, dict(invocation=OLD, ledger=str(OLD_LEDGER), terminal_event=prior_event,
                       batch_path=str(old_source), batch_sha256=OLD_BATCH, audit_path=str(original),
                       audit_sha256=archived["evidence_sha256"], original_final_sha256=OLD_FINAL_SHA)


def stage_source(label, attempt, rows):
    split, stage, side = label.split("/")
    a.require(label in m.STAGES and attempt == attempt.resolve() and attempt.parent == a.WORK/side/split,
              "attempt path or side")
    a.require(attempt != OLD_ATTEMPT, "old incomplete oracle-1 is excluded")
    states = [e["status"] for e in rows]
    a.require(rows and all(e["stage"] == label and e["attempt"] == str(attempt) for e in rows),
              "retry event/attempt mismatch")
    if states == ["reused"]:
        proof, source = source_driver(label, attempt)
    else:
        a.require(states == ["started","telemetry","completed"], "missing fresh start/completion or unsupported reuse")
        a.require(not events_for(OLD_LEDGER, label) or all(e.get("attempt") != str(attempt)
                  for e in events_for(OLD_LEDGER, label)), "fresh attempt overlaps prior ledger")
        proof = None
        source = dict(invocation=NEW, ledger=str(LEDGER), start_event=rows[0], terminal_event=rows[-1],
                      batch_path=str(RUN/"producer-at-bind.txt"), batch_sha256=NEW_BATCH)
    return proof, source


def worker(label, attempt):
    rows = events_for(LEDGER, label)
    proof, source = stage_source(label, attempt, rows)
    a.require(a.sha(RUN/"producer-at-bind.txt") == NEW_BATCH, "retry source snapshot")
    split, stage, side = label.split("/")
    driver = m.stage_file(RUN, f"{split}/segments/{side}") if stage == "diar" else None
    # The v1 verifier has one process-local expected source hash. Select it only
    # after establishing event lineage, never from the receipt being evaluated.
    a.BATCH_HASH = source["batch_sha256"]
    out = a.live(split, stage, side, attempt, driver)
    if proof is not None:
        for key in ("split","stage","side","receipt","receipt_sha256","identity","segments","mask","command","command_sha256"):
            a.require(out[key] == proof[key], f"reused driver differs from previous audit: {key}")
    if driver:
        driver_record = read(driver)
        out["driver_source"] = driver_record["source"]
        out["driver_audit_sha256"] = a.sha(driver)
    out.update(source=source, consuming_invocation=NEW, consuming_batch_sha256=NEW_BATCH,
               consuming_ledger=str(LEDGER), consuming_event=rows[-1], retry_verifier_sha256=a.sha(Path(__file__)))
    a.publish(m.stage_file(RUN, label), out)


def validate(run, label, attempt):
    a.require(run == RUN, "retry output path")
    with tempfile.TemporaryFile(dir=run) as trace:
        p = subprocess.run([sys.executable, "-I", "-B", __file__, "stage", label, attempt], stdin=subprocess.DEVNULL,
                           stdout=trace, stderr=trace)
        if p.returncode:
            trace.seek(max(0,trace.tell()-2400))
            raise ValueError(f"retry verifier exit {p.returncode}: {trace.read().decode(errors='replace').strip()}")
    path = m.stage_file(run, label)
    r = read(path)
    summary = {k:r[k] for k in ("receipt","receipt_sha256","segments","counts","sessions","tcpWER_percent",
                                 "within_tolerance","absolute_difference_pp") if k in r}
    return dict(status="verified", evidence=path.name, evidence_sha256=a.sha(path),
                producing_invocation=r["source"]["invocation"], producing_batch_sha256=r["identity"]["batch_sha256"],
                **summary)


def archive_ledger(ledger):
    data = (ledger/"events.jsonl").read_bytes()
    plan = (ledger/"plan.json").read_bytes()
    return dict(path=str(ledger), events_sha256=a.digest(data), events_jsonl=data.decode(),
                plan_sha256=a.digest(plan), plan=json.loads(plan))


def old_failure():
    final = pinned_json(OLD_RUN/"final.json", OLD_FINAL_SHA)
    side = final["stages"]["libri3-both/oracle/a"]
    a.require(side["status"] == "partial" and side["attempt"] == str(OLD_ATTEMPT), "prior final report")
    log = OLD_ATTEMPT/"decode.log"
    data = log.read_bytes()
    lines = data.decode(errors="replace").splitlines()
    failures = [i for i,line in enumerate(lines, 1) if "OSError: AF_UNIX path too long" in line]
    receipts = [str(p) for p in (OLD_ATTEMPT/"result.json",) if p.exists()]
    tables = [str(p) for p in OLD_ATTEMPT.rglob("all_session_wer.csv")]
    metrics = sum(l.startswith("Metrics {") for l in lines)
    a.require(failures and not (receipts or tables or metrics), "old attempt diagnostic changed")
    socket = BATCH.with_name("ipc-control.json")
    control = pinned_json(socket, "9ad705acf2e7841e50c9155b477daffd0b7c746e056d31072f3eb168c7ce4d73")
    a.require(control["old_producer_sha256"] == OLD_BATCH and control["fixed_producer_sha256"] == NEW_BATCH
              and control["observed_failed_decode"] == str(log), "IPC control provenance")
    path = OLD_RUN/"oracle-a-ipc-failure.json"
    record = dict(invocation=OLD, attempt=str(OLD_ATTEMPT), condition_id=a.IDS["libri3-both","oracle"],
                  producer_final_status=side["status"], audit_disposition="failed_before_score",
                  diagnostic="OSError: AF_UNIX path too long", log=str(log), log_sha256=a.digest(data),
                  exception_lines=failures, decode_iterations_reported_by_operator=0,
                  completed_metrics_lines=metrics, result_receipts=receipts, session_tables=tables,
                  score_eligible=False, original_final_sha256=OLD_FINAL_SHA, ledger=archive_ledger(OLD_LEDGER),
                  socket_control=dict(path=str(socket), sha256=a.sha(socket), **control))
    if path.exists():
        a.require(read(path) == record, "existing incident record differs")
    else:
        a.publish(path, record)
    return path


def original_audio():
    inputs = a.pinned()["inputs"]["libri3-both"]
    manifest = Path(inputs["manifest"])
    cuts, ordered = a.roster(manifest, inputs["manifest_sha256"], inputs["cuts"])
    a.require(ordered == inputs["ordered_cut_session_sha256"], "source manifest order")
    paths = {Path(s["source"]) for c in cuts for t in a.parts(c) for s in t["cut"]["recording"]["sources"]}
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(f"{path.relative_to(a.ART)}\t{a.sha(path)}\n".encode())
    size = sum(p.stat().st_size for p in paths)
    a.require((len(paths), size, digest.hexdigest()) ==
              (inputs["sources"], inputs["source_bytes"], inputs["source_sha256"]), "driver source audio digest")
    return dict(manifest=str(manifest), manifest_sha256=inputs["manifest_sha256"], sessions=len(cuts),
                ordered_cut_session_sha256=ordered, sources=len(paths), source_bytes=size, source_sha256=digest.hexdigest())


def bind():
    a.require(not os.environ.get("CUDA_VISIBLE_DEVICES") and proc_live(), "retry must be live with audit GPU hidden")
    unit = m.source_unit()
    a.require(unit.get("InvocationID") == NEW and unit.get("MainPID") == str(PID) and
              Path("/proc/sys/kernel/random/boot_id").read_text().strip().replace("-","") == BOOT,
              "retry process/invocation identity")
    command = Path(f"/proc/{PID}/cmdline").read_bytes().decode().strip("\x00").split("\x00")
    a.require(command[1:] == ["-B", str(BATCH), "run", "--retry", "libri3-both/oracle/a"], "retry argv")
    plan = pinned_json(LEDGER/"plan.json", PLAN_SHA)
    a.require(plan["cgroup"] == "/sys/fs/cgroup" + unit["ControlGroup"], "retry plan cgroup")
    batch = BATCH.read_bytes()
    a.require(a.digest(batch) == NEW_BATCH and a.sha(BATCH.with_name("direct.py")) == a.pinned()["direct_sha256"],
              "official source revision")
    # stdout carries the very same timestamped events; journald supplies trusted invocation and PID.
    result = subprocess.check_output(["journalctl","--user","--no-pager","-o","json",f"_PID={PID}",
             f"_BOOT_ID={BOOT}", f"_SYSTEMD_INVOCATION_ID={NEW}", f"_SYSTEMD_USER_UNIT={m.UNIT}"], text=True)
    journal = {r["MESSAGE"]:r["__CURSOR"] for r in map(json.loads,result.splitlines())}
    anchors = {}
    for label in sorted(DRIVERS):
        first, = events_for(LEDGER, label)
        message = json.dumps(first, separators=(",",":"))
        a.require(first["status"] == "reused" and message in journal, f"invocation journal anchor: {label}")
        anchors[label] = dict(event=first, journal_cursor=journal[message])
        source_driver(label, Path(first["attempt"]))
    failure = old_failure()
    audio = original_audio()
    RUN.mkdir()
    with (RUN/"producer-at-bind.txt").open("xb") as f:
        f.write(batch)
    a.publish(RUN/"binding.json", dict(utc=m.now(), invocation=NEW, producer=m.UNIT, producer_pid=PID,
              proc_start_ticks=TICKS, boot_id=BOOT, source_unit=unit, producer_command=command, ledger=str(LEDGER),
              plan_sha256=PLAN_SHA, journald_anchors=anchors, direct_sha256=a.pinned()["direct_sha256"],
              producing_batch_sha256=NEW_BATCH, archived_driver_batch_sha256=OLD_BATCH, prior_invocation=OLD,
              prior_incident=str(failure), prior_incident_sha256=a.sha(failure), driver_source_audio=audio,
              scorer=a.scorer_env(), monitor_sha256=a.sha(Path(m.__file__)), retry_sha256=a.sha(Path(__file__))))
    return unit


def main():
    bind()
    papers = {k:a.target(*k) for k in a.IDS if k[0] != "libri3-clean"}
    # The original monitor retains its fixed invocation in a separate interpreter.
    m.INVOCATION = NEW
    final = m.follow(RUN, LEDGER, papers, proc_live, validate=validate)
    a.publish(RUN/"terminal-ledger.json", dict(utc=m.now(), invocation=NEW, final_sha256=a.sha(RUN/"final.json"),
              prior_final_sha256=OLD_FINAL_SHA, producer_summary=final["producer_summary"], **archive_ledger(LEDGER)))


if __name__ == "__main__":
    if sys.argv[1:] == ["monitor"]:
        main()
    elif len(sys.argv) == 4 and sys.argv[1] == "stage":
        worker(sys.argv[2], Path(sys.argv[3]))
    else:
        raise SystemExit("expected monitor or stage LABEL ATTEMPT")
