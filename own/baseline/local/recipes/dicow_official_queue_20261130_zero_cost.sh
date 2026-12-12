#!/usr/bin/env bash
# DiCoW: the eight zero-cost conditions outside the approved scope that have a complete roster, on the official path, with the
# approved procedure and tools unchanged (PROTOCOL.md 2026-11-30 10:11 registration). Shortest first; per condition installation a
# then b; oracle: whole-condition decode; DiariZen segments: official segment driver, then the decode; then the launcher checks.
# A passed record by the current tool is never repeated. A driver that fails with pyannote's batch-32 out-of-memory message is
# re-run once with the registered allocator setting (expandable_segments, captured from the running driver). Table step DEFERRED.
#   setsid nohup bash recipes/dicow_official_queue_20261130_zero_cost.sh >> .artifacts/logs/dicow-official-queue-20261129.log 2>&1 < /dev/null &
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
suffix() { [ "$1" = b ] && echo -b || echo; }
done_step() { python3 tools/dicow_step_done.py "$@"; }  # read-only: passed record by the current tool on an unchanged cut set
capture() {  # $1 run, $2 installation: the running driver's allocator setting, from its own /proc environ
    python3 - "$1" "$2" <<'EOF'
import json, sys, time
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
                data[f'{run}:{side}:retry'] = dict(pid=int(proc.name), seen=time.strftime('%F %T'), argv=[a.decode() for a in argv if a],
                                                   PYTORCH_CUDA_ALLOC_CONF=env.get('PYTORCH_CUDA_ALLOC_CONF'))
                target.write_text(json.dumps(data, indent=1) + '\n')
                print('allocator of the running driver', run, side, env.get('PYTORCH_CUDA_ALLOC_CONF'), flush=True)
                sys.exit(0)
        except OSError:
            continue
    time.sleep(1)
EOF
}
driver() {  # $1 run, $2 installation: the official driver; once more with the registered allocator if batch 32 ran out of memory
    python3 -u tools/dicow_official_diar.py "$1" --installation "$2" && return 0
    local split=${1#dicow-}; split=${split%%-diar*}
    local attempt; attempt=$(ls -d .artifacts/outputs/dicow-official-diarizen-$2-$split/attempt-* | tail -1)
    if grep -q "batch_size ( 32) is probably too large" "$attempt/driver.log"; then
        local s; s=$(suffix "$2")
        cp -p "evidence/inputs/dicow-official-diarizen-driver$s-$1.json" "evidence/inputs/dicow-official-diarizen-driver$s-$1-failed-oom-$(date +%Y%m%d-%H%M).json"
        echo "== $(date '+%F %T') driver $2 $1 ran out of GPU memory at batch 32: one re-run with the registered allocator setting"
        capture "$1" "$2" &
        local watcher=$!
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u tools/dicow_official_diar.py "$1" --installation "$2"; local code=$?
        wait $watcher
        return $code
    fi
    return 1
}
launchers() {  # $1 run, $2 driver label prefix or empty
    for i in a b; do
        local s; s=$(suffix $i)
        local drv=()
        [ -n "$2" ] && drv=("evidence/inputs/dicow-official-diarizen-driver$s-$1.json")
        if done_step "evidence/inputs/dicow-launcher-batch$s-$1.json" tools/dicow_launcher_batch.py "${drv[@]}"; then
            echo "== $(date '+%F %T') launcher batch $i $1: passed record exists, not repeated"
        else
            step "dicow launcher batch $i $1" python3 -u tools/dicow_launcher_batch.py "$1" --installation $i
        fi
    done
}
oracle() {  # $1 run
    for i in a b; do
        local s; s=$(suffix $i)
        if done_step "evidence/inputs/dicow-official-full$s-$1.json" tools/dicow_official_full.py; then
            echo "== $(date '+%F %T') official $i $1: passed record exists, not repeated"
        else
            step "dicow official $i $1" python3 -u tools/dicow_official_full.py "$1" --installation $i
        fi
    done
    launchers "$1" ""
}
segments() {  # $1 DiariZen-segment run
    for i in a b; do
        local s; s=$(suffix $i)
        local drv="evidence/inputs/dicow-official-diarizen-driver$s-$1.json"
        if done_step "$drv" tools/dicow_official_diar.py; then
            echo "== $(date '+%F %T') driver $i $1: passed record exists, not repeated"
        else
            step "dicow official driver $i $1" driver "$1" $i || continue
        fi
        if done_step "evidence/inputs/dicow-official-full$s-$1.json" tools/dicow_official_full.py "$drv"; then
            echo "== $(date '+%F %T') decode $i $1: passed record exists, not repeated"
        else
            step "dicow official decode $i $1" python3 -u tools/dicow_official_full.py "$1" --installation $i
        fi
    done
    launchers "$1" diar
}
echo "== $(date '+%F %T') zero-cost DiCoW queue pid $$ started (PROTOCOL.md 2026-11-30 10:11); table step DEFERRED"
for split in libri2-clean libri2-both lsmix-3 libri3-clean; do
    oracle "dicow-$split-oracle-ctc-native"
    segments "dicow-$split-diar-direct-ctc-native"
done
echo "== dicow official queue (zero-cost outside the approved scope) done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
