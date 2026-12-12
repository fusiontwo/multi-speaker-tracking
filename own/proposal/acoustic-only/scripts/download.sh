#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
cfg=json.loads(Path("configs/model.json").read_text())
args=dict(repo_id=cfg["model"],revision=cfg["revision"],allow_patterns=["*.ckpt","hyperparams.yaml","label_encoder.txt"])
try:
    p=Path(snapshot_download(**args,local_files_only=True))
    if not all((p/n).is_file() for n in ["embedding_model.ckpt","classifier.ckpt","mean_var_norm_emb.ckpt","hyperparams.yaml","label_encoder.txt"]): raise FileNotFoundError
except (FileNotFoundError,OSError):
    p=Path(snapshot_download(**args))
dest=Path("checkpoint")
if not dest.exists(): dest.symlink_to(p.resolve(),target_is_directory=True)
assert dest.resolve()==p.resolve()
PY
manifest="$PWD/configs/checkpoint.sha256"
(cd checkpoint && sha256sum -c "$manifest")
