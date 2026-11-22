"""Repeat the released seeded sampler and score all source permutations at each output."""
from itertools import combinations
import json
from pathlib import Path
import subprocess
import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from evaluation.io import digest

ROOT = Path('results/metrics/native_compute')
ORIGINAL = Path('results/metrics/locata_arraydps/dev_recording1')


def compare(left, right, output):
    names = [f'trial0_{output}_s{i}.wav' for i in range(2)]
    waves = []
    for root in [left, right]:
        items = [sf.read(root / name, always_2d=True) for name in names]
        if len({(x.shape, sr) for x, sr in items}) != 1:
            raise ValueError('Source rates, lengths or microphone counts differ')
        waves.append(np.stack([x for x, sr in items]))
    if waves[0].shape != waves[1].shape:
        raise ValueError('Repeated sampler changed output shape')
    rows = []
    for mic in range(waves[0].shape[2]):
        x, y = [w[:, :, mic] - w[:, :, mic].mean(1, keepdims=True) for w in waves]
        corr = (x @ y.T) / np.outer(np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1))
        i, j = linear_sum_assignment(-abs(corr))
        for a, b in zip(i, j):
            r = np.clip(corr[a, b], -1, 1)
            rows.append(dict(output=output, channel=mic, left_source=int(a), right_source=int(b),
                             correlation=float(r), aligned_SI_SDR_dB=float(10*np.log10(max(r*r, 1e-16)/max(1-r*r, 1e-16)))))
    return rows


def main():
    cmd = json.loads((ORIGINAL/'command.json').read_text())['command']
    runs = {'previous': ORIGINAL, 'instrumented': ROOT/'arraydps_full_sampler'}
    for i in (1, 2):
        name = f'native_repeat_{i}'
        folder = ROOT / name
        if not (folder/'run.json').exists():
            folder.mkdir(exist_ok=True)
            args = list(cmd)
            args[args.index('--output') + 1] = str(folder)
            (folder/'command.json').write_text(json.dumps(args, indent=2)+'\n')
            with (folder/'sampler.log').open('w') as f:
                subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)
        runs[name] = folder
    comparisons = []
    receipts = {}
    for name, root in runs.items():
        d = json.loads((root/'run.json').read_text())
        if (d['steps'], d['channels'], d['measurements'][0]['seed'], d['checkpoint_sha256']) != (
            400, [0,1,2,3], 2026, json.loads((ORIGINAL/'run.json').read_text())['checkpoint_sha256']):
            raise ValueError('Sampler conditions differ')
        receipts[name] = dict(run_sha256=digest(root/'run.json'), measurements=d['measurements'][0],
                              waveforms={p.name:digest(p) for p in sorted(root.glob('trial*.wav'))})
    for (a, x), (b, y) in combinations(runs.items(),2):
        rows = compare(x,y,'reference') + compare(x,y,'virtual')
        comparisons.append(dict(left=a,right=b,source_matches=rows,
            min_abs_correlation=min(abs(r['correlation']) for r in rows),
            max_abs_correlation=max(abs(r['correlation']) for r in rows)))
    result = dict(seed=2026, reference_condition='One two-speaker LOCATA development recording. Four physical input microphones, mono reference and virtual waveform per source. Each output type matched by maximum absolute correlation over the two source permutations. SI-SDR removes gain and polarity.', runs=receipts, comparisons=comparisons, script_sha256=digest(__file__))
    (ROOT/'arraydps_repeatability.json').write_text(json.dumps(result, indent=2)+'\n')
    print([(r['left'],r['right'],r['min_abs_correlation'],r['max_abs_correlation']) for r in comparisons])


if __name__ == '__main__':
    main()
