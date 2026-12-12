#!/bin/bash
set -euo pipefail
d=audit/final-20261206
py=.artifacts/env/phasecoder-gpu/bin/python
for arm in slower-step delay-elevation azimuth-trunk; do
  [[ -s "$d/phase/transition-controls/$arm/comparison.json" ]] || "$py" -IB "$d/phase_gate4.py" "$arm"
  [[ -s "$d/phase/transition-controls/$arm/comparison.json" ]] || exit 74
done
[[ -s "$d/phase/registered-gate4/repeat-acoustic-routed/decision.json" ]] || "$py" -IB "$d/phase_gate4.py" repeat-acoustic-routed
[[ -s "$d/phase/registered-gate4/repeat-acoustic-routed/decision.json" ]] || exit 74
for arm in azimuth-trunk public6m; do
  [[ -s "$d/phase/channel-count/$arm.json" ]] || "$py" -IB "$d/phase_channel_count.py" "$arm"
done
for arm in azimuth-trunk public6m; do
  [[ -s "$d/phase/channel-positions/$arm.json" ]] || "$py" -IB "$d/phase_positions.py" "$arm"
done
for arm in all_eight split_pairs; do
  [[ -s "$d/phase/eight-training/$arm/development.json" ]] || "$py" -IB "$d/phase_eight.py" "$arm"
  [[ -s "$d/phase/eight-training/$arm/development.json" ]] || exit 74
done
[[ -s "$d/phase/transition-batch512/endpoint.json" ]] || "$py" -IB "$d/phase_batch512.py"
[[ -s "$d/phase/transition-batch512/endpoint.json" ]] || exit 74
[[ -s "$d/phase/source-support.json" ]] || "$py" -IB "$d/phase_source_support.py"
for arm in ramp-elevation-joint ramp-elevation-routed; do
  [[ -s "$d/phase/transition-controls/$arm/comparison.json" ]] || "$py" -IB "$d/phase_gate4.py" "$arm"
  [[ -s "$d/phase/transition-controls/$arm/comparison.json" ]] || exit 74
done
[[ -s "$d/phase/array-frame/endpoint.json" ]] || "$py" -IB "$d/phase_frame.py"
[[ -s "$d/phase/array-frame/rooms.json" ]] || "$py" -IB "$d/phase_frame_rooms.py"
[[ -s "$d/phase/array-frame/physical-development.json" ]] || "$py" -IB "$d/phase_tdoa.py"
for arm in moments_zero paper_lr; do
  [[ -s "$d/phase/batch512-optimizer/$arm/endpoint.json" ]] || "$py" -IB "$d/phase_batch512.py" "$arm"
  [[ -s "$d/phase/batch512-optimizer/$arm/endpoint.json" ]] || exit 74
done
for arm in ramp-distance-joint ramp-distance-routed; do
  [[ -s "$d/phase/transition-controls/$arm/comparison.json" ]] || "$py" -IB "$d/phase_gate4.py" "$arm"
  [[ -s "$d/phase/transition-controls/$arm/comparison.json" ]] || exit 74
done
