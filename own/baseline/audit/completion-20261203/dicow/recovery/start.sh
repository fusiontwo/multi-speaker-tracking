#!/bin/bash
set -eu
exec systemd-run --user --unit=dicow-nsf-b-token-recovery-1203 --working-directory="$PWD" -p MemoryHigh=14G -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue -p Nice=10 -p CPUWeight=20 -p IOWeight=20 /usr/bin/python3 -IB audit/completion-20261203/dicow/recovery/recover.py
