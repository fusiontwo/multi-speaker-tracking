"""Compare the released epoch-85 GPU output to all original demo channels and scores."""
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
from pact import extract, load_model
from src.helpers.utils import scale_invariant_signal_noise_ratio

parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--cuda-memory-gib', type=float)
parser.add_argument('--resume', action='store_true')
args = parser.parse_args()
if args.cuda_memory_gib:
    torch.cuda.set_per_process_memory_fraction(args.cuda_memory_gib * (1 << 30) / torch.cuda.get_device_properties(0).total_memory)
demo = repo / 'docs/demo'
release = json.loads((demo / 'manifest.json').read_text())
details = json.loads((demo / 'data.js').read_text().removeprefix('window.SPATEX_DEMO = ').strip().removesuffix(';'))
assert [{k: v for k, v in row.items() if k != 'channels'} for row in details['scenes']] == release['scenes']
checkpoint = repo / 'checkpoints/spatex_variable.pt'
config = repo / 'configs/spatex_variable.json'
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == release['checkpoint_sha256']
assert hashlib.sha256(config.read_bytes()).hexdigest() == release['configuration_sha256']
net = load_model(config, checkpoint, 'cuda')
args.output.mkdir(parents=True, exist_ok=args.resume)
results = []
for scene in details['scenes']:
    saved = args.output / (scene['id'] + '.completed.json')
    out = args.output / (scene['id'] + '.npy')
    if saved.exists():
        record = json.loads(saved.read_text())
        assert record['inputs_sha256'] == scene['source_hashes'] and record['output_sha256'] == hashlib.sha256(out.read_bytes()).hexdigest()
        results.append(record)
        continue
    def read(role):
        path = root / 'data/spatex-author-scenes' / (scene['id'] + '-' + role + '.wav')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == scene['source_hashes'][role]
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        assert sr == 8000 and data.shape == (48000, scene['microphones'])
        return torch.from_numpy(data.T.copy()).unsqueeze(0)

    mix = read('mixture')
    ref = read('target')
    xyz = torch.tensor(scene['mic_xyz'], dtype=torch.float32).unsqueeze(0)
    decode_record = args.output / (scene['id'] + '.decode.json')
    if args.resume and decode_record.is_file():
        meta = json.loads(decode_record.read_text())
        assert meta['inputs_sha256'] == scene['source_hashes'] and meta['checkpoint_sha256'] == release['checkpoint_sha256']
        assert meta['output_sha256'] == hashlib.sha256(out.read_bytes()).hexdigest() and meta['python'] == sys.executable
        predicted = np.load(out, allow_pickle=False)
        estimate = torch.from_numpy(predicted.T.copy()).unsqueeze(0)
    else:
        assert not out.exists()
        with torch.inference_mode():
            estimate = extract(net, mix, xyz, scene['azimuth']).cpu()
        predicted = estimate[0].numpy().T
        np.save(out, predicted)
        decode_record.write_text(json.dumps(dict(inputs_sha256=scene['source_hashes'], python=sys.executable,
            output_sha256=hashlib.sha256(out.read_bytes()).hexdigest(), checkpoint_sha256=release['checkpoint_sha256']), indent=2) + '\n')
    original, sr = sf.read(demo / scene['multichannel_download'], dtype='float32', always_2d=True)
    assert sr == 8000 and original.shape == predicted.shape and np.isfinite(predicted).all()
    delta = np.abs(predicted - original)
    scores = []
    for i, expected in enumerate(scene['channels']):
        target = ref[:, i:i+1]
        score = float(scale_invariant_signal_noise_ratio(estimate[:, i:i+1], target) -
                      scale_invariant_signal_noise_ratio(mix[:, i:i+1], target))
        scores.append(dict(channel=i+1, published=expected['si_snri'], observed=score, delta=score-expected['si_snri']))
    results.append(dict(scene=scene['id'], inputs_sha256=scene['source_hashes'], frames=48000,
                        output_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                        published_float_sha256=hashlib.sha256((demo / scene['multichannel_download']).read_bytes()).hexdigest(),
                        max_abs=float(delta.max()), mean_abs=float(delta.mean()), metrics=scores))
    saved.write_text(json.dumps(results[-1], indent=2) + '\n')
report = dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
              device=torch.cuda.get_device_name(0), peak_cuda_bytes=torch.cuda.max_memory_reserved(),
              checkpoint_sha256=release['checkpoint_sha256'], config_sha256=release['configuration_sha256'],
              label='Six-second author demos', scenes=results)
(args.output / 'recordings.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report), flush=True)
