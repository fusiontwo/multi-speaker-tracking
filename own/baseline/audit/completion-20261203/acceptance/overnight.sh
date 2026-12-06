#!/bin/bash
set -uo pipefail
r=audit/completion-20261203
python3 -B tools/acceptance_test.py
acceptance_rc=$?
python3 -IB "$r/acceptance/pass_bindings.py" && python3 -IB "$r/refresh.py" || exit 1
exit "$acceptance_rc"
