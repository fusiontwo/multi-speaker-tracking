#!/bin/bash
set -euo pipefail
unit=dicow-nsf-b-boot-guard-1204
if systemctl --user is-active --quiet "$unit"; then exit 0; fi
exec systemd-run --user --unit="$unit" --working-directory="$PWD" -p MemoryMax=160M -p MemorySwapMax=0 -p OOMScoreAdjust=0 /usr/bin/python3 -IB audit/completion-20261203/dicow/recovery/boot_guard.py
