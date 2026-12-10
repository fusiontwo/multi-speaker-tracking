"""Score the independent SPATEX check (recipes/spatex_official_20261202_independent.sh) with an own numpy implementation.

Definition (paper tables, docs/DATA_AND_METRICS.md "reference-channel SI-SNRi, SNRi"): channel 0 of output, target and
mixture; no zero-mean; SI-SNR = 10 log10(|a t|^2 / |a t - y|^2) with a = <y, t> / |t|^2; SNR = 10 log10(|t|^2 / |t - y|^2);
improvement = metric(output) - metric(mixture). Written independently of src/helpers/utils.py (float64 numpy, no eps).
Compares per scene with the GPU per-scene exports of installations A and B (AMP float16, loader budget 8/9/10).
Writes evidence/inputs/spatex-official-independent-20261202.json.
Usage: <env/spatex-gpu>/bin/python -I recipes/spatex_official_20261202_independent_score.py
"""
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf

base = Path(__file__).resolve().parents[1]
R = (base / '.artifacts').resolve()
O = R / 'outputs/spatex-official-20261202'
I = O / 'independent-cpu'
SUBSETS = ('1_4ch_fixed', '3_var_match', '4_var_unmatch', '9ch_match', '9ch_unmatch', '10ch_match', '10ch_unmatch')
EXP = {'9ch_match': 'spatex_variable_budget9', '9ch_unmatch': 'spatex_variable_budget9',
       '10ch_match': 'spatex_variable_budget10', '10ch_unmatch': 'spatex_variable_budget10'}


def si_snr(y, t):
    a = np.dot(y, t) / np.dot(t, t)
    return 10 * np.log10(np.sum((a * t) ** 2) / np.sum((a * t - y) ** 2))


def snr(y, t):
    return 10 * np.log10(np.sum(t ** 2) / np.sum((t - y) ** 2))


def main():
    out = dict(definition=__doc__.split('Usage')[0].strip(), subsets={})
    for s in SUBSETS:
        gpu = {}
        for inst in ('A', 'B'):
            path = O / ('eval-' + inst) / 'per_scene/seg_2s' / s / EXP.get(s, 'spatex_variable') / 'per_sample.csv'
            if path.is_file():
                gpu[inst] = {r['sample_id']: r for r in csv.DictReader(open(path))}
        rows = []
        for i in range(0, 500, 20):
            sid = '%06d' % i
            est, sr = sf.read(I / s / (sid + '.wav'), dtype='float64', always_2d=True)
            tgt, _ = sf.read(O / 'Testset/seg_2s' / s / 'target' / (sid + '.wav'), dtype='float64', always_2d=True)
            mix, _ = sf.read(O / 'Testset/seg_2s' / s / 'mixture' / (sid + '.wav'), dtype='float64', always_2d=True)
            assert sr == 8000 and est.shape == tgt.shape == mix.shape, (s, sid, est.shape, tgt.shape)
            assert np.isfinite(est).all()
            y, t, m = est[:, 0], tgt[:, 0], mix[:, 0]
            row = dict(sample_id=sid, channels=est.shape[1],
                       si_snri=si_snr(y, t) - si_snr(m, t), snri=snr(y, t) - snr(m, t))
            for inst in gpu:
                g = gpu[inst][sid]
                assert int(float(g['n_valid_mics'])) == est.shape[1]
                row['gpu_%s_si_snri' % inst] = float(g['reference_scale_invariant_signal_noise_ratio_i'])
                row['gpu_%s_snri' % inst] = float(g['reference_signal_noise_ratio_i'])
            rows.append(row)
        d = [abs(r['si_snri'] - r['gpu_A_si_snri']) for r in rows]
        e = [abs(r['snri'] - r['gpu_A_snri']) for r in rows]
        out['subsets'][s] = dict(
            scenes=len(rows), channels=sorted({r['channels'] for r in rows}),
            independent_mean_si_snri=statistics.mean(r['si_snri'] for r in rows),
            gpu_A_mean_si_snri_same_scenes=statistics.mean(r['gpu_A_si_snri'] for r in rows),
            gpu_B_mean_si_snri_same_scenes=statistics.mean(r['gpu_B_si_snri'] for r in rows) if 'B' in gpu else None,
            abs_diff_si_snri_mean=statistics.mean(d), abs_diff_si_snri_max=max(d),
            abs_diff_snri_mean=statistics.mean(e), abs_diff_snri_max=max(e), rows=rows)
        print('%-14s n=%d ch=%s  indep %.4f  gpuA %.4f  |d| mean %.4f max %.4f  (SNRi |d| max %.4f)' % (
            s, len(rows), out['subsets'][s]['channels'], out['subsets'][s]['independent_mean_si_snri'],
            out['subsets'][s]['gpu_A_mean_si_snri_same_scenes'], statistics.mean(d), max(d), max(e)))
    (base / 'evidence/inputs/spatex-official-independent-20261202.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
