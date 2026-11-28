"""Compare two traces written by equiv_driver.py, trial by trial (matched on seed and observation) and step by step.

For every stored state (x at the start of step i, and the returned sample as the last row):
  max_abs   max |a - b|
  rel_peak  max |a - b| / max |a|
  rel_l2    ||a - b||_2 / ||a||_2
`a` is the first (reference) trace.  Several reference traces may be given as a comma-separated list.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def load(paths):
    trials = {}
    reports = []
    for path in paths.split(','):
        with np.load(path) as archive:
            report = json.loads(str(archive['report']))
            kept = any(name.startswith('states_') for name in archive.files)
            report['state_steps'] = archive['state_steps'].tolist() if 'state_steps' in archive else list(range(report['steps'] + 1)) if kept else None
            reports.append(report)
            for index, trial in enumerate(report['trials']):
                key = (trial['seed'], trial['observation'])
                assert key not in trials, f'{key} appears twice in {paths}'
                trials[key] = dict(trial, states=archive[f'states_{index}'] if f'states_{index}' in archive else None,
                                   channel_one=archive[f'channel_one_{index}'], source=Path(path).name)
    return reports, trials


def difference(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    delta = np.abs(a64 - b64)
    return dict(max_abs=float(delta.max()), rel_peak=float(delta.max() / np.abs(a64).max()),
                rel_l2=float(np.sqrt((delta ** 2).sum() / (a64 ** 2).sum())), differing=int((a != b).sum()), total=int(a.size))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('reference')
    parser.add_argument('candidate')
    parser.add_argument('--json', type=Path)
    parser.add_argument('--steps', action='store_true', help='Print every step of every trial.')
    args = parser.parse_args()
    reference_reports, reference = load(args.reference)
    candidate_reports, candidate = load(args.candidate)
    for field in ('variant', 'steps', 'initialized_filter_step', 'ref_loss_max_step', 'ref_loss_snr_threshold', 'speakers',
                  'sampler_sha256', 'gamma', 'hop_length', 'state_steps'):
        values = {json.dumps(r[field]) for r in reference_reports + candidate_reports}
        assert len(values) == 1, (field, values)
    assert [m['pcm_sha256'] for m in reference_reports[0]['mixtures']] == [m['pcm_sha256'] for m in candidate_reports[0]['mixtures']]
    keys = [key for key in candidate if key in reference]
    assert keys, 'no common trial'
    summary = dict(reference=args.reference, candidate=args.candidate,
                   reference_modes=sorted({(r['mode'], r['threads']) for r in reference_reports}),
                   candidate_modes=sorted({(r['mode'], r['threads']) for r in candidate_reports}), trials=[])
    print(f"reference {summary['reference_modes']}  candidate {summary['candidate_modes']}  steps {reference_reports[0]['steps']}")
    print('trial seed          first!=0  state max_abs  rel_peak   rel_l2   | sample max_abs rel_l2   | ch1 max_abs rel_l2    | SNR ref/cand dB')
    for number, key in enumerate(keys):
        a, b = reference[key], candidate[key]
        channel = difference(a['channel_one'], b['channel_one'])
        if a['states'] is None or b['states'] is None:      # --no-states: only the kept reference-channel estimate
            summary['trials'].append(dict(seed=key[0], observation=key[1], channel_one=channel, likelihood=[a['likelihood'], b['likelihood']],
                                          first_differing_state=None, identical_sample=a['virtual_sha256'] == b['virtual_sha256'],
                                          identical_channel_one=a['channel_one_sha256'] == b['channel_one_sha256']))
            print(f"{number:<5d} {key[0]:<13d} (no states kept) sample identical {a['virtual_sha256'] == b['virtual_sha256']} | "
                  f"ch1 max_abs {channel['max_abs']:.3e} rel_l2 {channel['rel_l2']:.2e} | {a['likelihood']:.4f}/{b['likelihood']:.4f}")
            continue
        steps = [difference(x, y) for x, y in zip(a['states'], b['states'])]
        labels = reference_reports[0]['state_steps']
        first = next((labels[i] for i, d in enumerate(steps) if d['differing']), None)
        worst = max(steps, key=lambda d: d['max_abs'])
        sample = steps[-1]
        gates = None
        if a.get('snr_calls') and b.get('snr_calls'):
            calls = min(len(a['snr_calls']), len(b['snr_calls']))
            gates = dict(calls=calls, max_abs_snr_difference=max(abs(p - q) for p, q in zip(a['snr_calls'][:calls], b['snr_calls'][:calls])))
        summary['trials'].append(dict(seed=key[0], observation=key[1], first_differing_state=first, state_steps=labels, per_state=steps,
                                      sample=sample, channel_one=channel, likelihood=[a['likelihood'], b['likelihood']],
                                      identical_sample=a['virtual_sha256'] == b['virtual_sha256'],
                                      identical_channel_one=a['channel_one_sha256'] == b['channel_one_sha256'], guided_snr=gates))
        print(f"{number:<5d} {key[0]:<13d} {str(first):<9s} {worst['max_abs']:<14.3e} {worst['rel_peak']:<10.2e} {worst['rel_l2']:<8.2e} | "
              f"{sample['max_abs']:<14.3e} {sample['rel_l2']:<8.2e} | {channel['max_abs']:<11.3e} {channel['rel_l2']:<9.2e} | "
              f"{a['likelihood']:.4f}/{b['likelihood']:.4f}")
        if args.steps:
            for i, d in enumerate(steps):
                label = f'x[{labels[i]}]' if i < len(steps) - 1 else 'sample'
                print(f"      {label:<7s} max_abs {d['max_abs']:.3e}  rel_peak {d['rel_peak']:.2e}  rel_l2 {d['rel_l2']:.2e}  differing {d['differing']}/{d['total']}")
    report = reference_reports[0]
    if report['ref_loss_snr_threshold'] is not None:
        # release guidance: reference loss is used when snr < threshold and step < ref_loss_max_step; score call k belongs to step k // 2
        def gates(trial):
            calls = 2 * report['steps'] - 1
            assert len(trial['snr_calls']) >= calls
            return [snr < report['ref_loss_snr_threshold'] and k // 2 < report['ref_loss_max_step'] for k, snr in enumerate(trial['snr_calls'][:calls])]
        ref_gates = [gates(reference[key]) for key in keys]
        cand_gates = [gates(candidate[key]) for key in keys]
        mixed = [k for k in range(len(ref_gates[0])) if len({g[k] for g in ref_gates}) > 1]
        summary['reference_loss_gate'] = dict(threshold=report['ref_loss_snr_threshold'], decisions_identical=ref_gates == cand_gates,
                                              calls_with_reference_loss=[sum(g) for g in ref_gates],
                                              calls_where_trials_disagree=mixed, per_trial=[''.join('R' if v else '-' for v in g) for g in ref_gates])
        print('reference-loss gate per score call (R = reference loss used), one row per trial:')
        for row in summary['reference_loss_gate']['per_trial']:
            print('   ', row)
        print(f"gate decisions identical in both traces: {ref_gates == cand_gates}; score calls where the trials of the batch disagree: {len(mixed)} {mixed}")
    exact = all(t['identical_sample'] and t['identical_channel_one'] and t['first_differing_state'] is None for t in summary['trials'])
    summary['bitwise_identical'] = exact
    print('bitwise identical states, samples and reference-channel estimates:', exact)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    sys.exit(main())
