#!/usr/bin/env bash
# The remaining steps of recipes/dicow_official_queue_20261129.sh (same tools, commands, A/B separation, launcher checks and
# order), without its table step, which is DEFERRED (user message of about 21:15, 2026-11-29): tools/results.py stops at a known
# verdict-code conflict (PROTOCOL.md 20:18) until the prepared fix is applied after the last DiCoW condition. Started in place of
# the first queue instance (pid 101698, ended between its steps); it first waits for that instance's running step (WAIT_PID,
# LSMix-2 DiariZen decode a), so no step runs twice and no passed record is rewritten. Each condition is still scored by the
# official main.py inside its decode, and its A/B record and launcher check are written as before.
#   WAIT_PID=<pid> setsid nohup bash recipes/dicow_official_queue_20261129_rest.sh >> .artifacts/logs/dicow-official-queue-20261129.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
r=$(readlink -f .artifacts)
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
suffix() { [ "$1" = b ] && echo -b || echo; }
oracle() {  # $1 condition run
    for i in a b; do step "dicow official $i $1" python3 -u tools/dicow_official_full.py "$1" --installation $i; done
}
launcher() {
    for i in a b; do
        if passed_record tools/dicow_launcher_batch.py "evidence/inputs/dicow-launcher-batch$(suffix $i)-$1.json"; then
            echo "== $(date '+%F %T') launcher batch $i $1: passed record exists, not repeated"
        else
            step "dicow launcher batch $i $1" python3 -u tools/dicow_launcher_batch.py "$1" --installation $i
        fi
    done
}
segments() {  # $1 DiariZen-segment condition run
    for i in a b; do
        if passed_record tools/dicow_official_diar.py "evidence/inputs/dicow-official-diarizen-driver$(suffix $i)-$1.json"; then
            echo "== $(date '+%F %T') driver $i $1: passed record exists, not repeated"
        else
            step "dicow official driver $i $1" python3 -u tools/dicow_official_diar.py "$1" --installation $i || continue
        fi
        step "dicow official decode $i $1" python3 -u tools/dicow_official_full.py "$1" --installation $i
    done
}
tables() { echo "== $(date '+%F %T') table step DEFERRED (verdict-code fix pending, PROTOCOL.md 20:18 / 21:22); records written as usual"; }
echo "== $(date '+%F %T') remaining-steps queue pid $$ started; waiting for the running step pid ${WAIT_PID:-none} of the first instance"
[ -n "${WAIT_PID-}" ] && tail --pid="$WAIT_PID" -f /dev/null   # one long-lived child while waiting (the boundary script sees a running step)
run=dicow-lsmix-2-diar-direct-ctc-native
python3 -c "import json,sys; d=json.load(open('evidence/inputs/dicow-official-full-$run.json')); sys.exit(0 if d.get('passed') is True else 1)" 2>/dev/null \
    && echo "== $(date '+%F %T') decode a $run passed (run by the first instance)" || { echo "== $(date '+%F %T') decode a $run NOT passed"; failed+=("decode a $run"); }
# installation b of LSMix-2 DiariZen segments, then the rest in the registered order
if passed_record tools/dicow_official_diar.py "evidence/inputs/dicow-official-diarizen-driver-b-$run.json"; then
    echo "== $(date '+%F %T') driver b $run: passed record exists, not repeated"
    step "dicow official decode b $run" python3 -u tools/dicow_official_full.py "$run" --installation b
else
    step "dicow official driver b $run" python3 -u tools/dicow_official_diar.py "$run" --installation b \
        && step "dicow official decode b $run" python3 -u tools/dicow_official_full.py "$run" --installation b
fi
tables
oracle dicow-ami-ihm-oracle-ctc-native; launcher dicow-ami-ihm-oracle-ctc-native; tables
segments dicow-ami-sdm-diar-direct-ctc-native; tables
segments dicow-ami-ihm-diar-direct-ctc-native; tables
echo "== dicow official queue (remaining steps) done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
