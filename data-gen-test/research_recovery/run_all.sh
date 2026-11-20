#!/usr/bin/env bash
# Uses the saved local model/environment versions; resumes existing JSON outputs.
set -euo pipefail
task_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$task_root"
bash research_recovery/run_base.sh test_contracts.py
bash research_recovery/run_base.sh audit_prepare.py
bash research_recovery/run_base.sh e1_raw_asr.py
bash research_recovery/run_diar.sh
bash research_recovery/run_base.sh e2_spatial.py
bash research_recovery/run_diar.sh --source
bash research_recovery/run_base.sh prepare_overlap.py
bash research_recovery/run_diar.sh --synthetic
bash research_recovery/run_base.sh e3_overlap.py
bash research_recovery/run_base.sh spatial_templates.py
bash research_recovery/run_base.sh report_results.py
bash research_recovery/run_base.sh finalize.py
