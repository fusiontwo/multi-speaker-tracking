"""Run the unchanged frozen-package checks and identify new failures against the prior full run."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
root = here.parents[1]


def main():
    started = time.time_ns()
    env = os.environ.copy()
    library = root / ".artifacts/outputs/acceptance-io-tools/unpacked/usr/lib/nocache/nocache.so"
    io_library = None
    if library.is_file():
        io_library = hashlib.sha256(library.read_bytes()).hexdigest()
        if io_library != "59bfd1519e79da2988745b0de4955e38beab5221b5b7f8dc986f851bf8c5bb98":
            raise ValueError("Unexpected Ubuntu nocache library")
        env["LD_PRELOAD"] = " ".join(filter(None, (str(library), env.get("LD_PRELOAD"))))
        # Default nocache retains pages which were resident before the child opened a file.
        env.pop("NOCACHE_FLUSHALL", None)
    completed = subprocess.run([sys.executable, "-B", "tools/acceptance_test.py"], cwd=root, env=env)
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
    canonical = here/"diarizen-canonical-resume.json"
    canonical_sha = hashlib.sha256(canonical.read_bytes()).hexdigest() if canonical.exists() else None
    out = here/"package-acceptance.json"
    pending = out.with_suffix(".pending")
    pending.write_text(json.dumps(dict(report=str(report.relative_to(root)), previous=str(previous_path.relative_to(root)),
                                      sha256=hashlib.sha256(report.read_bytes()).hexdigest(), exit_code=completed.returncode,
                                      total=current["total"], passed=current["passed"], changes=changes, io_library_sha256=io_library,
                                      diarizen_canonical_resume_sha256=canonical_sha,
                                      failures_approved=current["failures_approved_scope"],
                                      failures_outside=current["failures_outside_scope"]), indent=2)+"\n")
    pending.replace(out)
    completed.check_returncode()


if __name__ == "__main__":
    main()
