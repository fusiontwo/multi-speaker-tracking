"""Check retry lineage gates without opening any ASR transcripts or invoking the scorer."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retry as r


def main(out):
    a = r.a
    binding = r.read(r.RUN/"binding.json")
    report, = [r.read(r.RUN/"report-000.json")]
    assert binding["invocation"] == report["invocation"] == r.NEW
    assert binding["ledger"] == report["ledger"] == str(r.LEDGER)
    assert binding["retry_sha256"] == a.sha(Path(r.__file__))
    assert r.pinned_json(r.OLD_RUN/"final.json", r.OLD_FINAL_SHA)["invocation"] == r.OLD
    assert a.sha(r.RUN/"producer-at-bind.txt") == r.NEW_BATCH
    incident = r.pinned_json(Path(binding["prior_incident"]), binding["prior_incident_sha256"])
    assert not incident["score_eligible"] and incident["ledger"]["events_sha256"] == a.sha(r.OLD_LEDGER/"events.jsonl")
    verified = {}
    for label in sorted(r.DRIVERS):
        stage = report["stages"][label]
        new = r.pinned_json(r.RUN/stage["evidence"], stage["evidence_sha256"])
        source = new["source"]
        old = r.pinned_json(Path(source["audit_path"]), source["audit_sha256"])
        assert source["invocation"] == r.OLD and old["identity"]["batch_sha256"] == r.OLD_BATCH
        assert new["consuming_invocation"] == r.NEW and new["consuming_batch_sha256"] == r.NEW_BATCH
        assert new["identity"] == old["identity"] and old["segments"] == new["segments"]
        assert new["receipt_sha256"] == old["receipt_sha256"] == a.sha(Path(old["receipt"]))
        assert new["consuming_event"]["status"] == "reused" and stage["status"] == "verified"
        verified[label] = dict(receipt_sha256=new["receipt_sha256"], **new["segments"])

    rejected = {}
    def reject(name, label, attempt, rows, expected):
        try:
            r.stage_source(label, attempt, rows)
        except ValueError as exc:
            assert expected in str(exc), (name, str(exc))
            rejected[name] = str(exc)
        else:
            raise AssertionError(f"accepted {name}")

    oracle = "libri3-both/oracle/a"
    first = r.OLD_ATTEMPT
    second = first.with_name("oracle-2")
    def rows(label, folder, *states):
        return [dict(stage=label, attempt=str(folder), status=s) for s in states]

    reject("old incomplete attempt marked completed", oracle, first,
           rows(oracle, first, "started","telemetry","completed"), "old incomplete")
    reject("uncompleted retry", oracle, second, rows(oracle, second, "started"), "missing fresh start")
    reject("prior decode offered as reuse", oracle, second, rows(oracle, second, "reused"), "reuse outside")
    label = "libri3-both/segments/b"
    wrong = r.a.WORK/"a/libri3-both/segments-1"
    reject("side A driver supplied for B", label, wrong, rows(label, wrong, "reused"), "attempt path or side")
    wrong = r.a.WORK/"b/libri3-both/segments-2"
    reject("other same-side driver attempt", label, wrong, rows(label, wrong, "reused"), "driver source invocation")
    label = "libri3-both/segments/a"
    actual = r.a.WORK/"a/libri3-both/segments-1"
    reject("old driver labelled newly produced", label, actual, rows(label, actual, "started","telemetry","completed"),
           "fresh attempt overlaps")
    _, authorized = r.stage_source(oracle, second, rows(oracle, second, "started","telemetry","completed"))
    assert authorized["batch_sha256"] == r.NEW_BATCH and authorized["invocation"] == r.NEW
    props = ("Id","InvocationID","Type","Restart","ActiveState","MainPID","MemoryMax","MemorySwapMax",
             "Nice","CPUWeight","IOWeight","RestrictAddressFamilies")
    unit = dict(line.split("=",1) for line in subprocess.check_output(["systemctl","--user","show",
                "dicow-direct-reaudit-20261203-retry.service", *["-p"+k for k in props]],text=True).splitlines())
    a.publish(out, dict(utc=r.m.now(), status="verified", verified_reused_drivers=verified,
              lineage_negative_controls=rejected, simulated_complete_retry_source=authorized["batch_sha256"],
              actual_retry_status_at_initial_report=report["stages"][oracle], unit_at_check=unit))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
