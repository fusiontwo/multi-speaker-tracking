#!/bin/bash
set -eu
name=$1 high=$2 limit=$3 stop=$4
shift 4
unit=baseline-${name}-1204
exec systemd-run --user --collect --unit="$unit" --working-directory="$PWD" \
    -p Type=exec -p KillMode=control-group -p TimeoutStopSec=5 -p OOMPolicy=stop \
    -p RestartForceExitStatus=75 -p RestartSec=45 \
    -p "MemoryHigh=${high}G" -p "MemoryMax=${limit}G" -p MemorySwapMax=0 -p Nice=10 -p IOWeight=25 \
    /usr/bin/python3 -IB audit/completion-20261203/resources/bounded.py "$name" \
        --high "$high" --limit "$limit" --stop "$stop" "$@"
