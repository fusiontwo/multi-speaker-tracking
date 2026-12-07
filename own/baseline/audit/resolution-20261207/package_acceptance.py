"""Run the unchanged frozen-package checks and identify new failures against the prior full run."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
root = here.parents[1]


def main():
    started = time.time_ns()
    completed = subprocess.run([sys.executable, "-B", "tools/acceptance_test.py"], cwd=root)
    reports = sorted((root/"evidence/inputs").glob("acceptance-test-*.json"), key=lambda x: x.stat().st_mtime_ns)
    report = reports[-1]
    if report.stat().st_mtime_ns < started:
        raise RuntimeError("The frozen checker exited before publishing its full result")
    current = json.loads(report.read_bytes())
    previous_path = root/"evidence/inputs/acceptance-test-20261203-1206.json"
    previous = json.loads(previous_path.read_bytes())
    assert set(current["checks"]) == set(previous["checks"])
    changes = {key: [previous["checks"][key]["ok"], row["ok"]] for key, row in current["checks"].items()
               if previous["checks"][key]["ok"] != row["ok"]}
    out = here/"package-acceptance.json"
    pending = out.with_suffix(".pending")
    pending.write_text(json.dumps(dict(report=str(report.relative_to(root)), previous=str(previous_path.relative_to(root)),
                                      sha256=hashlib.sha256(report.read_bytes()).hexdigest(), exit_code=completed.returncode,
                                      total=current["total"], passed=current["passed"], changes=changes,
                                      failures_approved=current["failures_approved_scope"],
                                      failures_outside=current["failures_outside_scope"]), indent=2)+"\n")
    pending.replace(out)
    completed.check_returncode()


if __name__ == "__main__":
    main()
