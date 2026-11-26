"""Recompute both Figure 2 pilot metrics directly from its saved waveform and input WAVs."""
import csv
import hashlib
import math
import sys
from types import SimpleNamespace

import numpy as np
import torch

from spatex_figure2 import directory, evidence, read, root, scenes, sha, source, subset, write

sys.path.insert(0, str(source))
from src.helpers.utils import scale_invariant_signal_noise_ratio
from src.training.dataset import SavedTSETestset
from src.training.eval_doa_preservation import _estimator_kwargs, estimate_doa_srp_phat, geometry_aware_error_deg


def main():
    folder = directory('pilot')
    scored = folder/'spatex_variable'/subset
    manifest = read(scored/'manifest.json')
    with (scored/'per_sample.csv').open() as stream:
        row, = csv.DictReader(stream)
    uid = row['sample_id']
    capture = read(folder/'waveforms/recordings.json')['outputs'][uid]
    wave = folder/'waveforms'/(uid+'.npz')
    assert sha(wave) == capture['file_sha256']
    inputs = SavedTSETestset(scenes, num_samples=1, max_n_mics=8)[0]
    with np.load(wave, allow_pickle=False) as packed:
        pcm = packed['output']
        assert list(pcm.shape) == capture['shape'] == [8,16000] and pcm.dtype == np.float32
        assert hashlib.sha256(pcm.tobytes()).hexdigest() == capture['pcm_float32_sha256']
        np.testing.assert_array_equal(packed['mic_mask'], inputs['mic_mask'].numpy())
    assert inputs['metadata']['sample_id'] == uid and inputs['mic_mask'].sum().item() == 4
    output = torch.from_numpy(pcm)
    target = inputs['target']
    xyz, mask = inputs['mic_xyz'], inputs['mic_mask']
    native_settings = _estimator_kwargs(SimpleNamespace(**manifest))
    azimuths = []
    for signal in (target, output):
        estimate = estimate_doa_srp_phat(signal, xyz, mic_mask=mask, activity_audio=target, **native_settings)
        assert estimate['valid_estimation']
        azimuths.append(estimate['est_azim_deg'])
    drift, _ = geometry_aware_error_deg(azimuths[1], azimuths[0], xyz, mask)
    def reference_score(signal):
        return scale_invariant_signal_noise_ratio(signal[None,:1], target[None,:1]).item()
    values = dict(label_est_azim_deg=azimuths[0], output_est_azim_deg=azimuths[1], doa_drift_deg=drift,
                  reference_scale_invariant_signal_noise_ratio_i=reference_score(output)-reference_score(inputs['mixture']))
    for key, value in values.items():
        assert math.isclose(value, float(row[key]), rel_tol=0, abs_tol=1e-5), (key, value, row[key])
    inputs_sha = {k: sha(scenes/k/(uid+'.wav')) for k in ('target','mixture')}
    result = dict(scene=uid, device='cpu', scorer_python=sys.executable, torch=torch.__version__,
                  raw_inputs_sha256=inputs_sha, geometry_sha256=sha(scenes/'meta'/(uid+'.json')),
                  captured_waveform=capture, values=values, official_csv_sha256=sha(scored/'per_sample.csv'))
    write(evidence/'spatex-figure2-pilot-wave.json',result)
    print(values)


if __name__ == '__main__':
    main()
