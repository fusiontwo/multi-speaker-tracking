#!/usr/bin/env bash
# Historical CPU migration is complete. Never address a stored PID on a rerun.
set -eu
exec bash "$(dirname "$0")/device.sh" css
