CPU acceptance after the DiariZen card wording correction (user "Execution Continuation & System Maintenance Approval" §5),
run by the main agent (not by an independent auditor; no re-audit was repeated): BASELINE_CARDS.md DiariZen limitation block and
header Strict PASS line edited 18:05-18:08, `python3 tools/reproduce.py --freeze` 18:08:34 (only frozen_at and git_head changed;
the card is referenced in BASELINES_FROZEN.json by path, not by hash), then `tools/acceptance_test.py` in a sandbox built as in
audit/reaudit-diarizen/acceptance/SANDBOX.txt (git clone --shared, rsync of own/baseline, .artifacts symlinked), 18:09:03-18:12:03,
TMPDIR in the sandbox, OMP_NUM_THREADS=2, nice 10. No GPU, no lease.
Result: 199/211 passed, approved-scope failures 0, exit 0; the 12 outside-scope failures are the same as run 3 (13:36).
real_before.txt / real_after.txt: the real master table, manifest, frozen file, REAUDIT.json, REPORT.md, evidence/*.csv and the
evidence/inputs listing, identical before and after.
