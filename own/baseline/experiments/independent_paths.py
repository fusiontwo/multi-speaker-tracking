"""Separate a new reproduction's output from the archived audit."""
import os
from pathlib import Path

AUDIT = Path(os.environ.get('INDEPENDENT_AUDIT_DIR', 'results/metrics/independent_audit'))
