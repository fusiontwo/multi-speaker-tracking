#!/usr/bin/env bash
# SPATEX independent check on the released test sets (directive section 12): the official single-file CLI pact.infer in the
# pinned CPU environment (env/spatex: Python 3.8, torch/torchaudio 2.4.1 = requirements.txt), every 20th scene (000000,
# 000020, ..., 000480: 25 per subset, 175 total, chosen by index only), no max_n_mics budget (all channels of the file).
# 9ch_* and 10ch_*: pact.infer refuses more than model_params.max_n_mics (8) slots (pact/inference.py:65-66), so those use
# independent-cpu/spatex_variable_model_maxmics10.json = the released config with only model_params.max_n_mics = 10 (no weight
# depends on it: strict load_state_dict passes and the state dict equals the 8-slot load). Validation-only path.
# Scored afterwards by recipes/spatex_official_20261202_independent_score.py with an own numpy SI-SNR/SNR implementation.
set -uo pipefail
R=/home/yereum/speech-official-XyMSS1
tree=$R/src/spatex
O=$R/outputs/spatex-official-20261202
I=$O/independent-cpu
py=$R/env/spatex/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
job() {
  local s=$1 id=$2 d=$I/$1
  mkdir -p "$d"
  [ -s "$d/$id.wav" ] && return 0
  "$py" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); json.dump({"mic_xyz": m["mic_xyz"]}, open(sys.argv[2],"w"))' \
      "$O/Testset/seg_2s/$s/meta/$id.json" "$d/$id.geometry.json"
  az=$("$py" -I -c 'import json,sys; print(repr(json.load(open(sys.argv[1]))["azim_deg"]))' "$O/Testset/seg_2s/$s/meta/$id.json")
  cfg=configs/spatex_variable.json; case $s in 9ch_*|10ch_*) cfg=$I/spatex_variable_model_maxmics10.json;; esac
  (cd "$tree" && nice -n 10 "$py" -m pact.infer --config "$cfg" --checkpoint checkpoints/spatex_variable.pt \
      --mixture "$O/Testset/seg_2s/$s/mixture/$id.wav" --geometry "$d/$id.geometry.json" --azimuth "$az" --output "$d/$id.wav" \
      --device cpu) >> "$d/infer.log" 2>&1 || echo "$s $id FAILED" >> "$I/failures.txt"
}
export -f job; export R tree O I py
for s in 1_4ch_fixed 3_var_match 4_var_unmatch 9ch_match 9ch_unmatch 10ch_match 10ch_unmatch; do
  for i in $(seq 0 20 480); do printf '%s %06d\n' $s $i; done
done | xargs -P 4 -L 1 bash -c 'job "$0" "$1"'
echo "done $(date '+%F %T')" >> "$I/done.txt"
