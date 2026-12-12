#!/usr/bin/env bash
# Final verification of the package once the DiCoW decodes and their official checks are done
# (recipes/dicow_final_checks.sh): both modes of the single command and the acceptance test, each with its exit status.
#   systemd-run --user --collect --working-directory=<baseline> --unit=strict-final-verification bash recipes/final_verification.sh
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
r=$(realpath "$base/.artifacts")
cd "$base"
export PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
# audit remediation 2026-11-28: a failed step stops the run (no freeze after a failure, audit/machinery/FINDINGS.md M6)
step() { echo "== $(date +%T) $1"; shift; "$@"; code=$?; echo "== exit $code $(date +%T)"; if [ $code -ne 0 ]; then echo "== final verification FAILED at: $1"; exit 1; fi; }
while systemctl --user is-active --quiet strict-dicow-final-checks.service strict-dicow-watchdog.service; do sleep 60; done
stamp=$(date +%Y%m%d-%H%M)
step "freeze" python3 tools/reproduce.py --freeze
step "single command, fresh sample (one invocation, all READY models)" python3 tools/reproduce.py --baselines --fresh-sample
step "single command, reuse verification" bash -c "python3 tools/reproduce.py --baselines > $r/logs/reproduce-baselines-reuse-$stamp.log 2>&1; code=\$?; cp $r/logs/reproduce-baselines-reuse-$stamp.log evidence/inputs/; exit \$code"
step "freeze with the new evidence" python3 tools/reproduce.py --freeze
step "acceptance test" python3 tools/acceptance_test.py
echo "== final verification done $(date +%T)"
