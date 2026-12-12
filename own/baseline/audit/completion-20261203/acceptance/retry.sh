#!/bin/bash
set -euo pipefail
while systemctl --user --quiet is-active phasecoder-real-g1-g2-1203 || ! awk '/MemAvailable/{exit !($2>=22*1024*1024)}' /proc/meminfo; do sleep 20; done
python3 -B tools/acceptance_test.py --negative-tests
exec python3 -B tools/acceptance_test.py
