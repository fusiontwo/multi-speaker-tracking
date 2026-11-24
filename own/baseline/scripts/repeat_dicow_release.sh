#!/usr/bin/env bash
# Decode the changed mask cases first, then every remaining AMI meeting in reverse order.
set -euo pipefail
out=${1:?output directory}
python=${2:?alternate Python executable}
mkdir -p "$out/meetings"
"$python" -m pip freeze >"$out/requirements.txt"
cp "$(dirname "$python")/../pyvenv.cfg" "$out/environment.cfg"
mapfile -t sessions < <(python3 - <<'PY'
import json
from pathlib import Path
roster = {r["session"] for r in json.loads(Path("docs/rebuild/ami_sdm.json").read_text())}
results = json.loads(Path("results/audit_16/diarizen_batches.json").read_text())["recordings"]
if set(results) != roster or len(roster) != 16:
    raise ValueError("AMI roster differs between inference and the release-mask comparison")
changed = sorted(s for s, r in results.items() if not r["equal"])
print("\n".join(changed + sorted(roster - set(changed), reverse=True)))
PY
)
[[ ${#sessions[@]} == 16 ]]
for sid in "${sessions[@]}"; do
    bash scripts/run_rebuild_guarded.sh --gpu env PYTHONHASHSEED=23 HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
        "$python" -m evaluation.rebuild.ami_target_asr checkpoints/dicow_v3_3_turbo docs/rebuild/ami_sdm.json \
        results/audit_16/diarizen-v1-release "$out/meetings" --paper-joint --waveforms .runtime/repro16_pristine_ami \
        --only "$sid" --compact-ctc
done
bash scripts/run_rebuild_guarded.sh env PYTHONPATH=.runtime/dicow_wer_ref .venv-gpu/bin/python -c \
    'import runpy,sys;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("evaluation.rebuild.dicow_timed_score",run_name="__main__")' \
    data_external/ami_sdm/EMMA_single_channel_real_diar_ami-sdm.json "$out/meetings" "$out/score.json" --complete
