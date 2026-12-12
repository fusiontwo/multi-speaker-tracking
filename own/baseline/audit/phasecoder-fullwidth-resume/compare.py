"""Check saved full-width recovery results and compare the two CPU installations."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main():
    reports = []
    for install in ("A", "B"):
        report = json.loads((HERE / f"result-{install}.json").read_bytes())
        assert report["status"] == "exact" and len(report["tests"]) == 4
        assert all(int(report["memory_events"][key]) == 0 for key in ("oom", "oom_kill"))
        assert report["cgroup_memory_peak_bytes"] <= int(report["limits"]["memory.max"])
        assert report["disk_preflight"]["fits"]
        crashes = [p for p in report["processes"] if p["run"] == "resume" and p["fault"]]
        assert len(crashes) == 8 and all(p["exit_code"] == -9 and p["injection"] for p in crashes)
        inside, = (p for p in crashes if p["fault"] == "micro-3-0")
        assert inside["committed"] == "s1-000002"
        trial = report["comparison"]
        expected = [(s, m) for s in range(8) for m in range(2)]
        assert [(s, m) for s, m, _, _ in trial["reference_trace"]] == expected
        assert len(trial["replay_visits"]) == 25 and sorted(set(map(tuple, trial["replay_visits"]))) == expected
        assert all(len(c["samples"]) == 2 for _, _, c, _ in trial["reference_trace"])
        assert len(trial["scheduled"]) == 7 and all(c["params"]["elements"] == 1533253 for c in trial["scheduled"])
        reports.append(report)
    a, b = reports
    assert a["packages"]["jax"]["location"] != b["packages"]["jax"]["location"]
    ca, cb = a["comparison"], b["comparison"]
    fields = ("scheduled", "scheduled_validation_digest", "reference_trace", "replay_visits", "observed_shapes",
              "sampler", "stage1_selected", "final", "data_step")
    matches = {key: ca[key] == cb[key] for key in fields}
    matches["inputs"] = a["fixture_sha256"] == b["fixture_sha256"]
    matches["sources"] = a["source_sha256"] == b["source_sha256"]
    matches["plan"] = {k:v for k,v in ca["plan"].items() if k != "created"} == {
        k:v for k,v in cb["plan"].items() if k != "created"}
    summary = dict(cross_install_equal=matches, result_sha256={
        i:hashlib.sha256((HERE / f"result-{i}.json").read_bytes()).hexdigest() for i in ("A", "B")})
    (HERE / "cross-install.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if all(matches.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
