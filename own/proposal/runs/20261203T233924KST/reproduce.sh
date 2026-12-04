#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export OVERNIGHT_RUN_ID=20261203T233924KST
exec python3 common/utils/reproduce.py "$@"
