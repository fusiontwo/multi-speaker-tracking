"""Assemble evidence/inputs/spatex-ditd-20261202.json (SPATEX dITD gap analysis; CPU only, no inference here).

Inputs: tools/spatex_ditd/ditd_summary.py output (CPU fp32 pact.infer outputs + GPU fp32/AMP batch-1 legs), the earlier
golden comparison (evidence/inputs/spatex-golden-comparison.json, 2026-11-28 batch-2 CUDA run on CE1 scenes), the official tree
(git diff 9f9f2b5..9d0cd2d of the metric code), torch / numpy argmax documentation strings.
"""
import json
import subprocess
import sys
from pathlib import Path

BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
R = Path('/home/yereum/speech-official-XyMSS1')
TREE = R / 'src/spatex'
OUT = BASE / 'evidence/inputs/spatex-ditd-20261202.json'


def sh(*a):
    return subprocess.run(list(a), capture_output=True, text=True).stdout


def main():
    summ = json.load(open(sys.argv[1]))
    gold = json.load(open(BASE / 'evidence/inputs/spatex-golden-comparison.json'))
    g = {k: dict(v['metrics']['dITD'], eval_batch_size=v.get('run', {}).get('eval_batch_size'), device=v.get('run', {}).get('device')) for k, v in gold['runs'].items()
         if 'dITD' in v.get('metrics', {})}
    diffstat = sh('git', '-C', str(TREE), 'diff', '--stat', '9f9f2b5', '9d0cd2d', '--', 'src/helpers/utils.py',
                  'src/training/network_TACDeFTAN2.py', 'src/training/eval.py', 'src/training/run_testsets.py',
                  'src/training/dataset.py').strip()
    impl_pairs = sum(v['pairs'] for v in summ['metric_implementation'].values())
    impl_changes = sum(c for v in summ['metric_implementation'].values() for k, c in v['lag_changes_vs_official_cpu32'].items() if 'abs64' not in k)
    abs_changes = sum(c for v in summ['metric_implementation'].values() for k, c in v['lag_changes_vs_official_cpu32'].items() if 'abs64' in k)
    impl_ties = sum(v['exact_ties_at_max'] for v in summ['metric_implementation'].values())
    fs = summ['full_set_ours_vs_authors']
    up = sum(v['ours_higher'] for v in fs.values())
    down = sum(v['ours_lower'] for v in fs.values())
    # partial GPU fp32 batch-1 leg on 3_var_match (cut by the 10-min S-lease limit) and prior full-set executions (CE1 scenes)
    import csv, io, math, statistics as st
    exp_csv = R / 'outputs/spatex-official-20261202/eval-A/per_scene/seg_2s/{s}/spatex_variable/per_sample.csv'
    def auth(sub):
        return {r['sample_id']: r for r in csv.DictReader(io.StringIO(sh('git', '-C', str(TREE), 'show',
                '9f9f2b5:results/per_scene/pact_full/%s.csv' % sub)))}
    part = [json.loads(x) for x in open(R / 'outputs/spatex-ditd-20261202/gpu-fp32-b1-3_var_match.jsonl.part')]
    ex = {r['sample_id']: r for r in csv.DictReader(open(str(exp_csv).format(s='3_var_match')))}
    au = auth('3_var_match')
    dd = [float(ex[r['sample_id']]['delta_ITD_gccphat_mean']) - r['delta_ITD_gccphat_mean'] for r in part]
    partial = {'scenes': len(part), 'note': 'first scenes in index order; cut at the 10-min S-lease limit; diagnostic only',
               'fp32_b1_equal_authors': sum(abs(r['delta_ITD_gccphat_mean'] - float(au[r['sample_id']]['delta_ITD_gccphat_mean'])) < 1e-3 for r in part),
               'amp_b8_equal_authors': sum(abs(float(ex[r['sample_id']]['delta_ITD_gccphat_mean']) - float(au[r['sample_id']]['delta_ITD_gccphat_mean'])) < 1e-3 for r in part),
               'amp_b8_vs_fp32_b1_scenes_differing': sum(abs(x) > 1e-3 for x in dd), 'sd_D_us': st.stdev(dd),
               'cuda_vs_cpu_lag_changes': sum(sum(int(a != b) for a, b in zip(r[sd]['dev32'], r[sd]['cpu32'])) for r in part for sd in ('pred', 'tgt')),
               'pairs_x2': 2 * sum(len(r['pairs']) for r in part)}
    rs = R / 'outputs/spatex-recovered-seed'
    prior = {}
    for sub, a, b, pa, pb in [
            ('1_4ch_fixed', 'cuda_amp_b2', 'cpu_fp32_b8', 'table-cuda/1_4ch_fixed/500', 'table-default-batch-cpu/1_4ch_fixed/500'),
            ('3_var_match', 'cuda_amp_b8', 'cuda_amp_b2', 'table-default-batch-cuda/3_var_match/500', 'table-cuda/3_var_match/500'),
            ('3_var_match', 'cuda_amp_b8', 'cpu_fp32_b8', 'table-default-batch-cuda/3_var_match/500', 'table-default-batch-cpu/3_var_match/500'),
            ('3_var_match', 'cuda_amp_b2', 'cpu_fp32_b8', 'table-cuda/3_var_match/500', 'table-default-batch-cpu/3_var_match/500')]:
        f = lambda q: {r['sample_id']: float(r['delta_ITD_gccphat_mean']) for r in csv.DictReader(open(rs / q / 'per_scene/seg_2s' / sub / 'spatex_variable/per_sample.csv'))}
        x, y = f(pa), f(pb)
        d = [x[k] - y[k] for k in x]
        prior['%s %s vs %s' % (sub, a, b)] = {'scenes_differing': sum(abs(v) > 1e-3 for v in d), 'mean_a': st.mean(x.values()),
                                               'mean_b': st.mean(y.values()), 'sd_D_us': st.stdev(d)}
    out = {
        'title': 'SPATEX dITD gap (+0.27..0.46 us vs paper): factor separation on the released scenes',
        'created_by': 'recipes/spatex_ditd_20261202_evidence.py',
        'inputs': {'summary': sys.argv[1], 'diag_tool': 'tools/spatex_ditd/ditd_diag.py',
                   'gpu_leg': 'recipes/spatex_ditd_gpu_20261202.sh (S lease, <= 10 min)',
                   'cpu_outputs': '.artifacts/outputs/spatex-official-20261202/independent-cpu (pact.infer, torch 2.4.1 CPU fp32, '
                                  'every 20th scene, 25 per subset; float WAV)'},
        'official_metric': {
            'code': 'src/helpers/utils.py compute_itd_gccphat: n = len1 + len2 padded to the next power of two (32768), '
                    'torch.fft.fft, R = S1 conj(S2) / (|.| + eps(float32)), irfft, lags -8..8 (max_delay_ms 1.0 at fs 8000), '
                    'torch.argmax, tau = lag / fs * 1e6; delta_ITD_gccphat = |ITD(pred) - ITD(target)| per pair; '
                    'network_TACDeFTAN2.metrics: mean over valid pairs (i < j), fs = 8000 hard-coded; scene mean -> subset mean',
            'paper': 'main.tex: "dITD (us) is estimated using GCC-PHAT with a 125-us lag grid"; "averaged over valid microphone '
                     'pairs within each mixture and then across mixtures"',
            'code_same_as_authors_archive_commit': {'git_diff_stat_9f9f2b5_9d0cd2d': diffstat or 'no difference'}},
        'factors': {
            'fft_implementation_and_precision': {
                'finding': 'no effect on fixed waveforms',
                'evidence': 'CPU fp32 outputs + released targets, all valid pairs of 7 x 25 scenes: lag changes of numpy f64/f32, '
                            'scipy f64 and a recomputed torch path vs the official torch CPU f32 lag = %d of %d pairs x 2 sides; '
                            'GPU legs: cuFFT (official function on CUDA) vs CPU = 0 of 6,000 (1_4ch_fixed, all 500 scenes) and '
                            '0 of 7,798 (3_var_match partial)' % (impl_changes, impl_pairs),
                'per_subset': summ['metric_implementation'],
                'cuda_vs_cpu_fft_on_same_tensors': {k: v['lag_changes_cuda_vs_cpu_numpy_scipy'] for k, v in
                                                    summ['gpu_legs'].items()}},
            'argmax_tie_breaking': {
                'finding': 'irrelevant: no exact tie at the maximum in any scored pair',
                'evidence': 'exact ties at the GCC-PHAT maximum: %d (CPU legs) + GPU legs %s; documented rule identical in all '
                            'stacks: torch.argmax 2.4.1 and 2.8.0 docstring "If there are multiple maximal values then the indices '
                            'of the first maximal value are returned"; numpy.argmax "the indices corresponding to the first '
                            'occurrence are returned"' % (impl_ties, {k: {s: v['lag_changes_cuda_vs_cpu_numpy_scipy'].get(
                                '%s/exact_ties' % s) for s in ('pred', 'tgt')} for k, v in summ['gpu_legs'].items()})},
            'interpolation': {'finding': 'not used by the paper or the official code (integer 125-us grid); nothing to separate',
                              'evidence': 'main.tex metric definition; compute_itd_gccphat has no interpolation; a parabolic '
                                          'sub-sample variant is recorded per pair only as a diagnostic (parabolic_us_np64)'},
            'correlation_peak_selection': {'finding': 'official = argmax of the real GCC-PHAT (no abs); an |cc| peak would be a different '
                                           'metric and is not used', 'evidence': 'argmax |cc| differs from the official lag on %d of '
                                           '%d pairs x 2 sides (diagnostic only)' % (abs_changes, impl_pairs)},
            'sampling_rate_and_lag_range': {'finding': 'identical', 'evidence': 'released WAVs 8 kHz PCM16 (wav_format_summary.json);'
                                            ' metric fs 8000 and +-1 ms (+-8 lags) hard-coded; the paper states 125-us grid'},
            'aggregation_and_rounding': {
                'finding': 'identical; the authors\' printed values are their per-scene means rounded to 2 decimals',
                'evidence': "authors' table3_pact.csv dITD 5.0000004425 = mean of their 500 per-scene values; table1 6.0000005; "
                            'paper prints 5.00 / 6.00; our table value 5.291667 = mean of our 500 per-scene exports'},
            'model_output_numerics_execution': {
                'finding': 'the whole gap: whole-lag flips of near-tied pairs under different execution numerics',
                'full_set_ours_vs_authors': {k: {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in fs.items()},
                'direction': {'ours_higher_scenes': up, 'ours_lower_scenes': down,
                              'note': 'flips go both ways; every differing scene differs by whole lag quanta (125/P us)'},
                'cpu_fp32_vs_gpu_amp_b8_vs_authors_25_scene_samples': {k: v['counts_equal'] for k, v in
                                                                       summ['per_scene_three_way'].items()},
                'gpu_batch1_legs': summ['gpu_legs'],
                'batch_composition_prior_record': {
                    'source': 'evidence/inputs/spatex-golden-comparison.json (2026-11-28, CUDA, torch 2.8, CE1 scenes = released '
                              'scenes up to 1 LSB) and audit/reaudit-spatex/VERDICT.json SPX-m3',
                    'runs': g,
                    'reading': "official CUDA evaluator at eval batch 2 equals the authors' 1_4ch_fixed per-scene dITD on 500/500 "
                               '(mean 5.0000004) while the release default batch 8 gives 5.2917 (487/500); on 3_var_match batch 8 '
                               'is closer (486/500) than batch 2 (440/500). The same model, data and metric give different '
                               'dITD means depending only on batch composition.'}},
            'near_tie_population': summ['near_tie_population'],
        },
        'gpu_fp32_b1_3_var_match_partial': partial,
        'prior_full_set_executions_CE1_scenes': prior,
        'gpu_time': 'S lease 10:58:33-11:08:33 (10 min; 1_4ch_fixed complete, 3_var_match 290/500, 9/10ch not run)',
        'conclusion': (
            "The dITD gap is not a data, code, metric-implementation, tie-breaking, interpolation, sampling-rate or aggregation "
            "difference. The official integer-lag GCC-PHAT argmax is invariant to the FFT implementation and precision on fixed "
            "waveforms and has no exact ties; the gap comes entirely from whole-lag flips of pairs whose two highest GCC-PHAT "
            "values are within ~1 % of each other, triggered by tiny model-output differences between executions (batch "
            "composition, AMP vs fp32, device kernels). The authors' archived per-scene values are one such execution (their "
            "1_4ch_fixed export equals our CUDA batch-2 execution scene for scene). No official code or environment difference "
            "was found that could be fixed; nothing was changed, and no setting was chosen to match the paper (batch 2 is NOT "
            "adopted for 1_4ch_fixed: the release default batch 8 stays the result)."),
    }
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out['factors'][k]['finding'] for k in out['factors'] if 'finding' in out['factors'][k]}, indent=1))


if __name__ == '__main__':
    main()
