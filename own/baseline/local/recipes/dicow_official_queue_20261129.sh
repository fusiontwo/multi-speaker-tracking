#!/usr/bin/env bash
# DiCoW official-tree queue of 2026-11-29, one serial queue in place of recipes/remediation_gpu_queue_rest.sh (its DiCoW part),
# recipes/remediation_gpu_followup4.sh (launcher checks) and recipes/remediation_gpu_followup3.sh (segment-driver conditions).
# Same tools, same commands, same A/B separation; only the order changes (user "PRIORITY OVERRIDE": shortest completion first;
# estimates from the 12:35 analysis, scaled from the measured LSMix-1 runs and the AMI EN2002a pilot):
#   1 LSMix-1 DiariZen segments (~1.7 h)  2 LSMix-2 oracle (~2.4 h)  3 AMI SDM oracle + launcher (~3.8 h)
#   4 LSMix-2 DiariZen (~2.9 h)  5 AMI IHM-mix oracle + launcher (~4.0 h)  6 AMI SDM DiariZen (~3.9 h)  7 AMI IHM-mix DiariZen (~4.0 h)
# Within a condition installation a runs before b; each segment-condition decode follows that installation's own driver run.
# Restart safety: tools/dicow_official_full.py already reuses a passed decode; here a driver or launcher step is skipped when its
# passed record (written by the current version of its tool) exists, so a restart never repeats a passed GPU step and never
# replaces a segment cut set that a decode already used. The tables are rebuilt after every condition (score at once).
#   setsid nohup bash recipes/dicow_official_queue_20261129.sh >> .artifacts/logs/dicow-official-queue-20261129.log 2>&1 < /dev/null &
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
# the waiting follow-up queues 3 and 4 are replaced by this queue (they only sleep until the rest queue's last line)
for unit in strict-remediation-followup3 strict-remediation-followup4; do
    timeout 20 systemctl --user stop "$unit" && echo "== $(date '+%F %T') stopped waiting unit $unit (replaced by this queue)"
done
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
tables() { step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'; }

segments dicow-lsmix-1-diar-direct-ctc-native; launcher dicow-lsmix-1-oracle-ctc-native; tables
oracle dicow-lsmix-2-oracle-ctc-native; launcher dicow-lsmix-2-oracle-ctc-native; tables
oracle dicow-ami-sdm-oracle-ctc-native; launcher dicow-ami-sdm-oracle-ctc-native; tables
segments dicow-lsmix-2-diar-direct-ctc-native; tables
oracle dicow-ami-ihm-oracle-ctc-native; launcher dicow-ami-ihm-oracle-ctc-native; tables
segments dicow-ami-sdm-diar-direct-ctc-native; tables
segments dicow-ami-ihm-diar-direct-ctc-native; tables
echo "== dicow official queue done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
