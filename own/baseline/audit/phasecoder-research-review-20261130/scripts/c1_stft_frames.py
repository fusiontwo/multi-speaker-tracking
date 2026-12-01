"""Check 1c: number of STFT frames produced by the official get_mag_phase_features for 4000 and 4352 samples; hparams.
Writes out/c1_stft_frames.json."""
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path('/home/yereum/proj/multi-speaker/own/baseline')
PRISTINE = (PKG / '.artifacts').resolve() / 'src/phasecoder-pristine-7db2e47c'
sys.path.insert(0, str(PRISTINE))
from phasecoder_jax import model_hparams, utils  # noqa: E402
import jax  # noqa: E402

hp = model_hparams.HParams()
res = dict(backend=jax.default_backend(), utils_file=utils.__file__, hparams=dict(num_frames=hp.num_frames,
           window_size=hp.window_size, hop_size=hp.hop_size, num_output_azimuths=hp.num_output_azimuths))
for n in (4000, 4352, 3968, 4096):
    f = utils.get_mag_phase_features(np.zeros((1, n, 8), np.float32), hparams=hp)
    res[f'samples_{n}'] = list(map(int, f.shape))
# linearity of the magnitude feature in the input scale (no normalisation): features of 10*x vs x
x = np.random.default_rng(0).standard_normal((1, 4000, 8)).astype(np.float32) * 0.01
f1 = np.asarray(utils.get_mag_phase_features(x, hparams=hp))
f2 = np.asarray(utils.get_mag_phase_features(10 * x, hparams=hp))
M = f1.shape[-1] // 2
res['mag_ratio_for_x10_input'] = float(np.median(f2[..., :M] / np.maximum(f1[..., :M], 1e-12)))
res['phase_max_abs_diff_for_x10_input'] = float(np.max(np.abs(np.angle(np.exp(1j * (f2[..., M:] - f1[..., M:]))))))
out = PKG / 'audit/phasecoder-research-review-20261130/out/c1_stft_frames.json'
out.write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps(res, indent=1))
