#!/bin/bash
set -eu
src=audit/completion-20261203/diarizen/overnight.sh
source <(sed '/^exec /,$d' "$src")
exec taskset -c 0-3 /usr/bin/python3 -IBu audit/run-20261205/diarizen_pending.py
