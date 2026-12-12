"""Exercise terminal journal drain, partial outcomes, and exclusive report publication locally."""
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monitor as m
import rescore as a


def check(output):
    fixture_session = {"ref_sha256":"ref", "hyp_sha256":"hyp", **dict.fromkeys(a.COUNTS, 1)}
    calls = []
    with tempfile.TemporaryDirectory(dir=a.HERE) as tmp:
        run = Path(tmp)
        journal = run / "events.jsonl"

        def emit(rows):
            with journal.open("a") as f:
                for label, state in rows:
                    print(json.dumps(dict(stage=label, status=state, attempt=str(run/"fixture-attempt"))), file=f)

        def fake_verify(run, label, attempt):
            calls.append(label)
            if label == "nsf/oracle/a":
                raise ValueError("fixture receipt mismatch")
            record = m.stage_file(run, label)
            a.publish(record, dict(per_session={"fixture":fixture_session}))
            return dict(status="verified", tcpWER_percent=10.0, within_tolerance=True, evidence=record.name)

        first = [("libri3-both/oracle/a","reused"), ("nsf/segments/a","failed"),
                 ("nsf/diar/a","blocked_driver"), ("libri3-both/diar/a","started")]
        last = [("libri3-both/oracle/b","completed"), ("nsf/oracle/a","completed"), ("nsf/oracle/b","deferred")]
        emit(first)
        transitions = iter([True, False])
        snapshots = []

        def finish(_):
            path = run / "report-000.json"
            snapshots.append(a.sha(path))
            emit(last)

        papers = {key:a.target(*key) for key in a.IDS if key[0] != "libri3-clean"}
        final = m.follow(run, run, papers, lambda:next(transitions), fake_verify, finish)
        assert snapshots == [a.sha(run/"report-000.json")]
        assert final["final"] and not final["audit_complete"] and final["producer_summary"]["status"] == "missing"
        assert final["stages"]["nsf/diar/a"]["status"] == "blocked_driver"
        assert final["stages"]["nsf/segments/a"]["status"] == "failed"
        assert final["stages"]["nsf/oracle/b"]["status"] == "deferred"
        assert final["stages"]["nsf/oracle/a"]["status"] == "audit_failed"
        assert final["stages"]["libri3-both/diar/a"]["status"] == "partial"
        assert "tcpWER_percent" not in final["stages"]["libri3-both/diar/a"]
        assert len(calls) == len(set(calls)) == 3
        conditions = {k:v["status"] for k,v in final["conditions"].items()}
        assert sorted(conditions.values()) == ["both_verified","failed","partial","partial"]
        assert final["conditions"][a.IDS["libri3-both","oracle"]]["absolute_ab_difference_pp"] == 0
        original = a.sha(run/"final.json")
        try:
            a.publish(run/"final.json", {})
        except FileExistsError:
            assert a.sha(run/"final.json") == original
        else:
            raise AssertionError("published over an existing report")
        # Exercise the normal producer summary and every-stage-verified exit path.
        clean = run/"normal"
        clean.mkdir()
        with (clean/"events.jsonl").open("x") as f:
            for label in m.STAGES:
                print(json.dumps(dict(stage=label, status="completed", attempt=str(run/"fake"))), file=f)
        a.publish(clean/"summary.json", dict(statuses=dict.fromkeys(m.STAGES,"completed")))
        def all_verified(dir_, label, attempt):
            path = m.stage_file(dir_, label)
            a.publish(path, dict(per_session={"fixture":fixture_session}))
            return dict(status="verified", tcpWER_percent=10.0, within_tolerance=True, evidence=path.name)
        normal = m.follow(clean, clean, papers, lambda:False, all_verified)
        assert normal["audit_complete"] and normal["producer_summary"]["status"] == "matched"
    positive = json.loads((a.HERE/"controls/validation.json").read_bytes())["completed"]
    n = positive["counts"]
    control = dict(sessions=positive["sessions"], tcp_errors=n["errors"], tcp_length=n["length"],
                   tcpWER_percent=positive["tcpWER_percent"])
    rejections = []
    for key in control:
        try:
            a.verify_summary(dict(control, **{key:control[key]+1}), positive)
        except ValueError:
            rejections.append(key)
        else:
            raise AssertionError(f"accepted altered {key}")
    a.publish(output, dict(status="passed", lifecycle_evidence="synthetic journal and stage results",
              abrupt_exit_condition_states=conditions, clean_exit_verified_stages=len(normal["stages"]),
              final_event_drained=True, completed_stage_verified_once=True, previous_report_preserved=True,
              duplicate_publication_rejected=True, altered_receipt_fields_rejected=rejections))


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
