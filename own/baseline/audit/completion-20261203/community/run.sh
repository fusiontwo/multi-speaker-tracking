#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/community
python3 -IB "$r/fetch.py"
.artifacts/env/data/bin/python -IB "$r/frames.py"
exec .artifacts/env/community/bin/python -IB "$r/compare.py"
