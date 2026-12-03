#!/usr/bin/env bash
# Only "run" starts a transient unit. No timer, install or automatic restart.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
base=$(cd -- "$here/../.." && pwd -P)
mode=${1:-plan}
if (( $# )); then shift; fi
cmd=(systemd-run --user --wait --collect --unit=dicow-direct-20261203
     "--working-directory=$base" -p Type=exec -p MemoryAccounting=yes
     -p MemoryHigh=14G -p MemoryMax=16G -p MemorySwapMax=0
     -p OOMPolicy=continue -p KillMode=control-group -p Restart=no
     /usr/bin/python3 -B "$here/batch.py" run "$@")
case "$mode" in
    plan) exec /usr/bin/python3 -B "$here/batch.py" plan "$@" ;;
    show) printf '%q ' "${cmd[@]}"; printf '\n' ;;
    run) exec "${cmd[@]}" ;;
    *) echo "Usage: $0 [plan|show|run] [--gpu INDEX] [--retry SPLIT/STAGE/SIDE]" >&2; exit 2 ;;
esac
