#!/usr/bin/env bash
# After the DiCoW decodes (recipes/dicow_watchdog.sh reports both workers done): the official-implementation check (release
# torch 2.7.0 environment + untouched commit 4f100c0, tools/dicow_official_tree_check.py) on every DiCoW dataset type and
# segmentation that has none yet, then re-scoring and the remaining-conditions table. Each check takes both GPU leases
# for about five minutes, so it runs only when the decodes no longer need the GPU. A failed step is logged and the next one runs.
#   systemd-run --user --collect --working-directory=<baseline> --unit=strict-dicow-final-checks bash recipes/dicow_final_checks.sh
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
step() { echo "== $(date +%T) $1"; shift; "$@" || echo "FAILED (exit $?) $(date +%T)"; }
official() { env DICOW_OFFICIAL_ENV=dicow-official-torch270 python3 tools/dicow_official_tree_check.py "$@"; }
while systemctl --user is-active --quiet strict-dicow-watchdog.service night-dicow-w1.service night-dicow-w2.service; do sleep 60; done
echo "== $(date +%T) decodes finished"
# in the approved setting or already Strict PASS, with only an indirect check so far
step "LibriSpeechMix 1 DiariZen" official torch270-lsmix-1-diar dicow-lsmix-1-diar-direct-ctc-native group-00000 --first 32
step "AMI IHM-mix oracle, first session" official torch270-ami-ihm-oracle dicow-ami-ihm-oracle-ctc-native group-00000 --first 1
step "AMI IHM-mix DiariZen, first session" official torch270-ami-ihm-diar dicow-ami-ihm-diar-direct-ctc-native group-00000 --first 1
step "Libri2Mix clean DiariZen" official torch270-libri2-clean-diar dicow-libri2-clean-diar-direct-ctc-native group-00000 --first 32
# decoded tonight
step "Libri2Mix both DiariZen" official torch270-libri2-both-diar dicow-libri2-both-diar-direct-ctc-native group-00000 --first 32
step "LibriSpeechMix 3 DiariZen" official torch270-lsmix-3-diar dicow-lsmix-3-diar-direct-ctc-native group-00000 --first 32
step "Libri3Mix clean oracle" official torch270-libri3-clean-oracle dicow-libri3-clean-oracle-ctc-native group-00000 --first 32
step "Libri3Mix clean DiariZen" official torch270-libri3-clean-diar dicow-libri3-clean-diar-direct-ctc-native group-00000 --first 32
step "Libri3Mix both oracle" official torch270-libri3-both-oracle dicow-libri3-both-oracle-ctc-native group-00000 --first 32
step "Libri3Mix both DiariZen" official torch270-libri3-both-diar dicow-libri3-both-diar-direct-ctc-native group-00000 --first 32
step "NOTSOFAR DiariZen, first session" official torch270-nsf-diar dicow-nsf-diar-direct-ctc-native group-00000 --first 1
step "re-score DiCoW" python3 tools/results.py --model dicow
step "status levels" python3 tools/status_levels.py
step "remaining conditions" python3 tools/remaining_conditions.py
echo "== checks done $(date +%T)"
