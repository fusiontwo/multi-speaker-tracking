"""Create tiny, synthetic files to test the archive; contains no ML code."""
import json
import os
from pathlib import Path

folder = Path(os.environ["EXP_ARTIFACT_DIR"])
(folder / "storage-check.txt").write_text("research-workflow-storage-check-v1\n")
Path(os.environ["EXP_METRICS_PATH"]).write_text(json.dumps({"archive_check": 1}))
print("Storage check: synthetic artifact and metrics created.")
