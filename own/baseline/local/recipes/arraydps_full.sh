#!/usr/bin/env bash
set -euo pipefail
root=$(realpath "$(dirname "$0")/../.artifacts")
data=$(realpath "${1:?SMS-WSJ root}")
out=$(realpath -m "${2:?new output directory}")
bash "$(dirname "$0")/arraydps_official_source.sh"
cd "$root/src/arraydps-paper"
"$root/env/arraydps/bin/python" - "$data" <<'CHECK'
import sys
import re
import soundfile as sf
from pathlib import Path
base=Path(sys.argv[1])
observations=list((base/'observation/test_eval92').glob('*.wav'))
assert len(observations)==1332, f'Expected 1332 observations, found {len(observations)}'
indices=set()
for wav in observations:
    m=re.fullmatch(r'(\d+)_([A-Za-z0-9]+)_([A-Za-z0-9]+)',wav.stem)
    if not m or m[2]==m[3]:raise ValueError(wav.name)
    indices.add(int(m[1]))
    info=sf.info(str(wav))
    if info.samplerate!=8000 or info.channels!=6:raise ValueError(f'Expected 8 kHz, 6-channel SMS-WSJ: {wav}')
    for part in ['early','tail']:
        for source in [0,1]:
            p=base/part/'test_eval92'/f'{wav.stem}_{source}.wav'
            if not p.is_file(): raise FileNotFoundError(p)
            other=sf.info(str(p))
            assert (other.frames,other.channels,other.samplerate)==(info.frames,info.channels,info.samplerate)
assert indices==set(range(1332))
CHECK
mkdir "$out"
"$root/env/arraydps/bin/python" separate.py \
  --diffusion_model_type 'anechoic' \
  --config_path 'conf/conf_libritts_unet1d_attention_8k.yaml' \
  --architecture 'unet_1d_att' \
  --checkpoint "$root/models/arraydps/model_ckpt.pt" \
  --root_dir "$data" \
  --num_speakers 2 \
  --reverb 1 \
  --n_channels 3 \
  --num_steps 400 \
  --max_trials 5 \
  --snr_stop 35 \
  --max_trials2 5 \
  --snr_stop2 14 \
  --max_trials3 5 \
  --snr_stop3 10 \
  --sigma_max 0.8 \
  --rho 10 \
  --schurn 30 \
  --xi 2.0 \
  --n_fft 512 \
  --hop_length 128 \
  --lambda_reg 0.002 \
  --n_frames_past 13 \
  --n_frames_future 0 \
  --fcp_epsilon 0.001 \
  --ref_loss_weight 0.3 \
  --ref_loss_snr_threshold 20 \
  --ref_loss_max_step 200 \
  --use_warm_initialization 1 \
  --warm_initialization_rescale 1 \
  --warm_initialization_sigma 0.057 \
  --initialized_filter_step 100 \
  --save_dir "$out" \
  --n_samples 1332 \
  --blind 1 \
  --start_sample 0
