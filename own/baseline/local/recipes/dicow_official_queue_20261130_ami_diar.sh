#!/usr/bin/env bash
# The two AMI DiariZen-segment conditions of the approved DiCoW scope, after their segment drivers ran out of GPU memory at
# 02:10-02:12 (PROTOCOL.md 2026-11-30 02:13): the same steps and tools as recipes/dicow_official_queue_20261129_rest.sh
# (`segments`: per installation a then b, the official segment driver, then the whole-condition decode in one official process),
# with one change, registered before this run: the driver steps run with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (the
# allocator setting the approved DiariZen batch-32 measurement uses on this 16 GB GPU). The decodes run exactly as before. While
# each driver runs, its process's own environment is captured into evidence/inputs/dicow-official-diarizen-driver-allocator-20261130.json.
# The table step stays DEFERRED (PROTOCOL.md 21:22). The launcher checks run beside it (recipes/dicow_diar_launcher_20261129.sh).
#   setsid nohup bash recipes/dicow_official_queue_20261130_ami_diar.sh >> .artifacts/logs/dicow-official-queue-20261129.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
failed=()
step() { local name=$1; shift; echo "== $(date '+%F %T') start: $name"; "$@"; local code=$?; echo "== $(date '+%F %T') end: $name exit $code";
         [ $code -eq 0 ] || failed+=("$name"); return $code; }
passed_record() {  # $1 tool, $2 record path: passed, written by the current tool version, and (driver) its cut set unchanged
    python3 - "$1" "$2" <<'EOF'
import hashlib, json, sys
from pathlib import Path
tool, record = map(Path, sys.argv[1:3])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = json.loads(record.read_bytes()) if record.is_file() else {}
ok = d.get('passed') is True and d.get('tool_sha256') == sha(tool)
if ok and 'diar_manifest' in d:
    ok = bool(d['diar_manifest']) and Path(d['diar_manifest']).is_file() and sha(d['diar_manifest']) == d.get('diar_manifest_sha256')
sys.exit(0 if ok else 1)
EOF
}
capture() {  # $1 run, $2 installation: the running driver process's allocator setting, read from its own /proc environ
    python3 - "$1" "$2" <<'EOF'
import json, os, sys, time
from pathlib import Path
run, side = sys.argv[1:3]
split = run.removeprefix('dicow-').split('-diar')[0]
target = Path('evidence/inputs/dicow-official-diarizen-driver-allocator-20261130.json')
for _ in range(1200):
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc/'cmdline').read_bytes().split(b'\0')
            if len(argv) > 1 and argv[1].endswith(b'utils/diarizen_diar.py') and f'dicow-official-diarizen-{side}-{split}/'.encode() in b' '.join(argv):
                env = dict(kv.split('=', 1) for kv in (proc/'environ').read_bytes().decode(errors='replace').split('\0') if '=' in kv)
                data = json.loads(target.read_bytes()) if target.is_file() else {}
                data[f'{run}:{side}'] = dict(pid=int(proc.name), seen=time.strftime('%F %T'), argv=[a.decode() for a in argv if a],
                                             PYTORCH_CUDA_ALLOC_CONF=env.get('PYTORCH_CUDA_ALLOC_CONF'))
                target.write_text(json.dumps(data, indent=1) + '\n')
                print('allocator of the running driver', run, side, env.get('PYTORCH_CUDA_ALLOC_CONF'), flush=True)
                sys.exit(0)
        except OSError:
            continue
    time.sleep(1)
print('driver process not seen', run, side, flush=True)
EOF
}
driver() {  # $1 run, $2 installation
    capture "$1" "$2" &
    local watcher=$!
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u tools/dicow_official_diar.py "$1" --installation "$2"; local code=$?
    wait $watcher
    return $code
}
suffix() { [ "$1" = b ] && echo -b || echo; }
segments() {  # $1 DiariZen-segment condition run
    for i in a b; do
        if passed_record tools/dicow_official_diar.py "evidence/inputs/dicow-official-diarizen-driver$(suffix $i)-$1.json"; then
            echo "== $(date '+%F %T') driver $i $1: passed record exists, not repeated"
        else
            step "dicow official driver $i $1 (expandable_segments)" driver "$1" $i || continue
        fi
        step "dicow official decode $i $1" python3 -u tools/dicow_official_full.py "$1" --installation $i
    done
}
echo "== $(date '+%F %T') AMI DiariZen-segment queue pid $$ started (PROTOCOL.md 2026-11-30 02:13)"
segments dicow-ami-sdm-diar-direct-ctc-native
echo "== $(date '+%F %T') table step DEFERRED (verdict-code fix pending, PROTOCOL.md 20:18 / 21:22); records written as usual"
segments dicow-ami-ihm-diar-direct-ctc-native
echo "== $(date '+%F %T') table step DEFERRED (verdict-code fix pending, PROTOCOL.md 20:18 / 21:22); records written as usual"
echo "== dicow official queue (AMI DiariZen segments) done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
