#!/usr/bin/env bash
# DiCoW launcher check for the DiariZen-segment conditions (PROTOCOL.md, registered 2026-11-29 17:18; closes the 12:46 open point).
# Runs beside recipes/dicow_official_queue_20261129.sh (pid given as $1), which cannot take new steps while it runs: for each
# DiariZen-segment condition of the approved scope, in the queue's order, installation a then b, it waits until that installation's
# whole-condition decode passed on its own driver's cut set, then runs tools/dicow_launcher_batch.py once (the tool takes both GPU
# leases for its mini decode, so it is serial with the queue; an even item count needs no GPU). A passed record written by the
# current tool version is never repeated. It ends when every check ran, or when the queue ended without a condition's decode.
#   setsid nohup bash recipes/dicow_diar_launcher_20261129.sh <queue pid> >> .artifacts/logs/dicow-diar-launcher-20261129.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
queue_pid=$1
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
failed=()
suffix() { [ "$1" = b ] && echo -b || echo; }
ready() {  # $1 run, $2 installation: the decode passed on the cut set of the installation's passed driver record
    python3 - "$1" "$2" <<'EOF'
import json, sys
from pathlib import Path
run, i = sys.argv[1:3]
s = '-b' if i == 'b' else ''
load = lambda p: json.loads(Path(p).read_bytes()) if Path(p).is_file() else {}
driver = load(f'evidence/inputs/dicow-official-diarizen-driver{s}-{run}.json')
full = load(f'evidence/inputs/dicow-official-full{s}-{run}.json')
ok = driver.get('passed') is True and full.get('passed') is True and full.get('diarization_manifest_sha256') == driver.get('diar_manifest_sha256')
sys.exit(0 if ok else 1)
EOF
}
done_record() {  # $1 run, $2 installation: passed launcher record by the current tool on the current driver cut set
    python3 - "$1" "$2" <<'EOF'
import hashlib, json, sys
from pathlib import Path
run, i = sys.argv[1:3]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
p = Path(f"evidence/inputs/dicow-launcher-batch{'-b' if i == 'b' else ''}-{run}.json")
d = json.loads(p.read_bytes()) if p.is_file() else {}
ok = d.get('passed') is True and d.get('tool_sha256') == sha('tools/dicow_launcher_batch.py') and d.get('diar_manifest') \
     and Path(d['diar_manifest']).is_file() and sha(d['diar_manifest']) == d.get('diar_manifest_sha256')
sys.exit(0 if ok else 1)
EOF
}
echo "== $(date '+%F %T') started beside the DiCoW queue pid $queue_pid"
for run in dicow-lsmix-1-diar-direct-ctc-native dicow-lsmix-2-diar-direct-ctc-native dicow-ami-sdm-diar-direct-ctc-native \
           dicow-ami-ihm-diar-direct-ctc-native; do
    for i in a b; do
        if done_record "$run" "$i"; then echo "== $(date '+%F %T') launcher batch $i $run: passed record exists, not repeated"; continue; fi
        until ready "$run" "$i"; do
            if ! kill -0 "$queue_pid" 2>/dev/null && ! ready "$run" "$i"; then
                echo "== $(date '+%F %T') queue ended without a passed decode $i $run; stopping"; failed+=("no decode $i $run")
                echo "== done $(date '+%F %T'); failed: ${failed[*]}"; exit 1
            fi
            sleep 60
        done
        echo "== $(date '+%F %T') start: dicow launcher batch $i $run"
        python3 -u tools/dicow_launcher_batch.py "$run" --installation "$i"; code=$?
        echo "== $(date '+%F %T') end: dicow launcher batch $i $run exit $code"
        [ $code -eq 0 ] || failed+=("launcher $i $run")
    done
done
echo "== $(date '+%F %T') done; failed: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
