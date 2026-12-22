#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
unset NEMO_GPU
export THREADS=${THREADS:-1}
source env.sh
case "${1:-verify}" in
 verify)
  sha256sum -c data/splits/SHA256SUMS data/splits/confirm.sha256 configs/stress.sha256 configs/locked.sha256 configs/contrast.sha256 configs/middle.sha256 configs/cpu_holdout.sha256 configs/robust.sha256 configs/ali.sha256 logs/phase_frozen.sha256
  python tests/validate.py
  python tests/blind.py
  sha256sum -c logs/before_rescore.sha256
  ;;
 prepare)
  python data/freeze.py
  python data/scenes.py audio "$THREADS"
  python data/scenes.py maps "$THREADS"
  python data/confirm.py
  python data/stress.py
  ;;
 train)
  bash scripts/train_run.sh "${2:-replica}"
  ;;
 replay)
  python inference/replay.py N01 N11 $(printf 'confirm_%04d ' {0..15})
  bash scripts/heldout.sh stress
  bash scripts/heldout.sh prefix
  bash scripts/heldout.sh middle
  bash scripts/heldout.sh ali
  ;;
 prefix)
  nice -n 18 models/nemo.sh inference/real_cpu.py
  bash scripts/heldout.sh prefix
  ;;
 middle)
  nice -n 19 models/nemo.sh inference/middle.py
  bash scripts/heldout.sh middle
  ;;
 ali)
  python data/ali.py
  nice -n 19 models/nemo.sh inference/middle.py ali
  bash scripts/heldout.sh ali
  ;;
 score)
  for d in confirm stress N01 N11 prefix middle ali; do python evaluation/score.py "$d"; done
  python evaluation/preservation.py
  python evaluation/phat.py
  python evaluation/diagnostics.py confirm stress N01 N11 prefix middle ali
  python evaluation/aggregate.py confirm stress N01 N11 prefix middle ali
  python evaluation/strict_extra.py ali stress middle
  python evaluation/action_audit.py
  python evaluation/report.py
  ;;
 hardware)
  bash deployment/check.sh
  python deployment/verify.py
  models/nemo.sh tests/live.py
  models/nemo.sh hardware/paced.py m5 nemo efficient full
  models/nemo.sh hardware/quant.py
  ;;
 *) echo 'expected verify | prepare | train | replay | prefix | middle | ali | score | hardware';exit 1;;
esac
