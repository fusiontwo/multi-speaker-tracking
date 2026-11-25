"""Trace the original WAVs, released float outputs and fresh GPU outputs through the author's scorer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
repo = root / 'src/spatex'
sys.path.insert(0, str(repo))
from src.helpers.utils import scale_invariant_signal_noise_ratio
from src.training.network_TACDeFTAN2 import metrics

demo = repo / 'docs/demo'
data = json.loads((demo / 'data.js').read_text().split(' = ', 1)[1].strip().rstrip(';'))
parser = argparse.ArgumentParser()
parser.add_argument('--run', type=Path, default=root / 'outputs/spatex-author-gpu')
parser.add_argument('--output', type=Path, default=base / 'evidence/inputs/spatex-author-metrics.json')
args = parser.parse_args()
folder = args.run
gpu = json.loads((folder / 'recordings.json').read_text())
assert gpu['checkpoint_sha256'] == data['checkpoint_sha256']

def wave(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    y, rate = sf.read(path, dtype='float32', always_2d=True)
    assert rate == 8000
    return torch.from_numpy(y.T.copy()).unsqueeze(0)

def compare(scene, mix, ref, estimate):
    raw = metrics(mix, estimate, ref)
    spatial = {}
    for key, file_key, multiplier in [('delta_IPD_mean', 'delta_ipd', 1), ('delta_ILD_mean', 'delta_ild', 1),
                                      ('delta_ITD_gccphat_mean', 'delta_itd_us', 1000000)]:
        observed = float(raw[key][0]) * multiplier
        spatial[file_key] = dict(published=scene[file_key], observed=observed, delta=observed - scene[file_key])
    signal = []
    for i, row in enumerate(scene['channels']):
        ref_i = ref[:, i:i+1]
        score = float(scale_invariant_signal_noise_ratio(estimate[:, i:i+1], ref_i) -
                      scale_invariant_signal_noise_ratio(mix[:, i:i+1], ref_i))
        signal.append(dict(channel=i+1, published=row['si_snri'], observed=score, delta=score-row['si_snri']))
    return dict(spatial=spatial, channel_SI_SNRi=signal)

torch.set_num_threads(1)
report = []
for scene, fresh in zip(data['scenes'], gpu['scenes']):
    assert scene['id'] == fresh['scene'] and scene['source_hashes'] == fresh['inputs_sha256']
    audio = root / 'data/spatex-author-scenes'
    mix, ref = [wave(audio / (scene['id'] + '-' + name + '.wav'), scene['source_hashes'][name])
                for name in ('mixture', 'target')]
    original = wave(demo / scene['multichannel_download'], fresh['published_float_sha256'])
    path = folder / (scene['id'] + '.npy')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == fresh['output_sha256']
    estimate = torch.from_numpy(np.load(path, allow_pickle=False).T.copy()).unsqueeze(0)
    report.append(dict(scene=scene['id'], published_prediction=compare(scene, mix, ref, original),
                       raw_inference=compare(scene, mix, ref, estimate)))
out = dict(scorer_python=sys.executable, scorer_torch=torch.__version__, raw_gpu_run=gpu, conditions=report)
args.output.write_text(json.dumps(out, indent=2) + '\n')
