#!/bin/bash
# Approval-round SIMULATION in a sandbox copy (independent DiCoW re-audit, phase 2a (v3 patches; same steps as patches_round_simulation.sh)). NOT an audit entry, never the real tree.
# Both patches applied; the DiCoW scope narrowed to the two LibriSpeechMix datasets and audit/REAUDIT.json entries written with the
# sandbox's current fingerprints (auditor "SANDBOX SIMULATION"), only so that status_levels computes DiCoW READY and the freeze and
# acceptance exercise the DiCoW package entries. Acceptance runs with GIT_OPTIONAL_LOCKS=0 (git status does not rewrite the index of
# the source repositories under .artifacts) and PYTHONDONTWRITEBYTECODE=1; it writes evidence/inputs/acceptance-test-*.json and
# tables in the sandbox only. CUDA hidden.
#   bash patches_round_simulation.sh SANDBOX_PACKAGE_ROOT OUT_DIR
set -u
P=$1; O=$2
G=$(dirname "$(readlink -f "$0")")/patches_guarded_run.py
case "$P" in /home/yereum/proj/multi-speaker/own/baseline*) echo "refusing: real package"; exit 2;; esac
export CUDA_VISIBLE_DEVICES= GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1 GUARD_ALLOW_SCRIPTS=status_levels.py
cd "$P" || exit 2
python3 - <<'EOF'
import json
p='research_baseline/approved_scope.json'
d=json.load(open(p))
d['models']['dicow']['datasets']=['LibriSpeechMix 1 speaker','LibriSpeechMix 2 speakers']
open(p,'w').write(json.dumps(d,indent=2)+'\n')
EOF
python3 - <<'EOF'
import json,subprocess,sys
models={}
for m in ('community','diarizen','dixtral','dicow'):
    fp=json.loads(subprocess.check_output([sys.executable,'tools/status_levels.py','--fingerprint',m],text=True))
    models[m]=dict(verdict='VERIFIED',auditor='SANDBOX SIMULATION (not an audit)',date='2026-11-30 00:00',report='none',**fp)
open('audit/REAUDIT.json','w').write(json.dumps(dict(models=models),indent=1)+'\n')
EOF
nice -n 10 python3 "$G" "$P" "$P/tools/status_levels.py" > "$O/sim-status-levels.log" 2>&1; echo "status_levels exit $?"
nice -n 10 python3 "$G" "$P" "$P/tools/reproduce.py" --freeze > "$O/sim-freeze.log" 2>&1; echo "freeze exit $?"
cp research_baseline/BASELINES_FROZEN.json "$O/sim-BASELINES_FROZEN.json"
( time nice -n 10 python3 tools/acceptance_test.py ) > "$O/sim-acceptance.log" 2>&1; echo "acceptance exit $?"
