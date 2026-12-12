#!/usr/bin/env bash
set -euo pipefail
while systemctl --user is-active --quiet proposal-systems-revision-text-extension || systemctl --user is-active --quiet proposal-systems-revision-astra; do sleep 10; done
d=figures/overnight/20261204_systems_revision/code
for s in language_score language_audit detected_language language_report; do evaluation/.venv/bin/python "$d/$s.py"; done
