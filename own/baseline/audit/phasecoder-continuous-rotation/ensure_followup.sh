#!/usr/bin/env bash
# Idempotently install the lease-timeout successor for the existing original waiter.
set -euo pipefail
cd "$(dirname "$0")"
unit=phasecoder-continuous-rotation-followup.service
if systemctl --user is-active --quiet "$unit"; then exit 0; fi
if systemd-run --user --unit="$unit" --collect --service-type=exec \
    --property=RuntimeMaxSec=infinity --property=CPUAffinity=4-7 \
    --working-directory="$PWD" /usr/bin/python3 -IB "$PWD/one_shot.py" follow-after-timeout; then
    exit 0
fi
# Concurrent registrations have the same unit name.
systemctl --user is-active --quiet "$unit"
