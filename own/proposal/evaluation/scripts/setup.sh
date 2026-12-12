#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${PYTHON:-python3.11}" -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -c configs/packages.lock
bash scripts/install_text_normalizer.sh
.venv/bin/python -m pip list --format=freeze --exclude pip --exclude setuptools --exclude wheel > logs/packages.txt
