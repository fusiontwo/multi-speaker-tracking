#!/bin/bash
set -euo pipefail
base=$(pwd -P)
src=$base/audit/completion-20261203/diarizen
primary=diarizen-v2-aishell4-full-cpu
while [[ ! -f "$base/audit/completion-20261203/spatex/equal/block-results/summary.json" ]] ||
      ! awk '/MemAvailable/{exit !($2>=24*1024*1024)}' /proc/meminfo; do
    [[ $(systemctl --user show "$primary" -p FreezerState --value) == frozen ]] || exit 0
    sleep 20
done
[[ $(systemctl --user show "$primary" -p FreezerState --value) == frozen ]] || exit 0
if [[ -s "$src/continue.path" ]]; then stage=$(cat "$src/continue.path"); else
    stage=$(mktemp -d /dev/shm/diarizen-v2-cache-XXXXXXXX)
    echo "$stage" > "$src/continue.path"
fi
[[ $(stat -c %a "$stage") == 700 && $(stat -f -c %T "$stage") == tmpfs ]]
mkdir -p "$stage/cache"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled PYANNOTE_METRICS_ENABLED=0 TMPDIR=/tmp/job/cache XDG_CACHE_HOME=/tmp/job/cache MPLCONFIGDIR=/tmp/job/cache
taskset -c 0-3 bwrap --die-with-parent --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp \
    --bind "$stage" /tmp/job --chdir "$base" "$(realpath .artifacts)/env/diarizen-gpu/bin/python" -IB "$src/resume_meeting.py" /tmp/job
python3 -IB - "$stage" "$src" <<'PY'
from pathlib import Path
import hashlib,json,os,sys,tempfile
p,d=map(Path,sys.argv[1:])
r=json.loads((p/'result.json').read_bytes());g=p/r['uid'];c=g/'comparison';a=c/'attempt-cache-continuation'
names={'continued-stages.json':g/'stages.json','continued-hyp.rttm':a/'hyp.rttm','continued-dscore.txt':c/'dscore.txt',
       'continued-md-eval.txt':c/'md-eval.txt','continued-native-receipt.json':a/'receipt.json','continued.json':p/'result.json'}
assert sum(x.stat().st_size for x in names.values())<1000000
for f,k in [(names['continued-stages.json'],'stage_compare_sha256'),(names['continued-hyp.rttm'],'continued_rttm_sha256'),
            (names['continued-native-receipt.json'],'continued_receipt_sha256')]:
    assert hashlib.sha256(f.read_bytes()).hexdigest()==r[k]
for k,path in names.items():
    data=path.read_bytes()
    with tempfile.NamedTemporaryFile(dir=d) as f:
        f.write(data);f.flush();os.fsync(f.fileno())
        try:os.link(f.name,d/k)
        except FileExistsError:assert (d/k).read_bytes()==data
PY
