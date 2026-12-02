"""Compose the PROTOCOL.md Outcome block text of the PLLM stream from the score/run files (numbers are not hand-copied)."""
import json
import sys
import time
from pathlib import Path

O = Path('/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202')
PAPER = {'Synthetic': {'sft': [4.75, 3.15, 0.75, 76.76, 10.63, 0.0, 5.25, 3.32, 0.73, 44.92, 8.77, 0.0],
                       'baseline': [74.28, 83.87, 1.45, 48.44, 6.40, 0.0, 89.38, 38.25, 1.48, 39.65, 23.71, 8.33]},
         'RSL2019': {'sft': [11.92, 8.68, 1.28, 73.83, 51.80, 42.86, 20.11, 10.05, 1.51, 52.73, 48.41, 42.86],
                     'baseline': [91.65, 66.18, 1.05, 53.91, 30.55, 16.67, 90.09, 13.47, 1.32, 38.09, 42.90, 35.41]}}
SPLIT = {'Synthetic': 'test', 'RSL2019': 'rsl'}


def vals(d):
    t1, t3 = d['T1']['primary'], d['T3']['primary']
    return [t1['mae_az_deg'], t1['mae_el_deg'], t1['mae_dist_m'], d['T2']['accuracy_pct'], d['T3']['wer']['wer_mean_pct'],
            d['T3']['wer']['wer_median_pct'], t3['mae_az_deg'], t3['mae_el_deg'], t3['mae_dist_m'], d['T4']['accuracy_pct'],
            d['T4']['wer']['wer_mean_pct'], d['T4']['wer']['wer_median_pct']]


def f(v, n=2):
    return 'n/a' if v is None else f'{v:.{n}f}'


def line(ds, cond, A):
    p = PAPER[ds][cond]
    o = vals(A)
    nm = ['T1 az', 'el', 'dist', 'T2 acc', 'T3 WER mean', 'median', 'T3 az', 'el', 'dist', 'T4 acc', 'T4 WER mean', 'median']
    parts = []
    for k, (n, pv, ov) in enumerate(zip(nm, p, o)):
        d = '' if ov is None else f' ({ov - pv:+.2f})'
        parts.append(f'{n} {f(ov, 3 if n == "dist" else 2)} vs {pv}{d}')
    return '; '.join(parts)


def main():
    out = []
    S = {s: json.loads((O / f'eval/score-A-{s}.json').read_text()) for s in ('test', 'rsl') if (O / f'eval/score-A-{s}.json').exists()}
    AB = {s: json.loads((O / f'eval/score-AB-{s}.json').read_text()) for s in ('test', 'rsl') if (O / f'eval/score-AB-{s}.json').exists()}
    for ds in ('Synthetic', 'RSL2019'):
        for cond, label in (('sft', 'SFT substitute (fine-tuned) vs paper "Gemma SFT (Ours)"'),
                            ('baseline', 'untuned substitute vs paper "Gemma (Baseline)"')):
            A = S.get(SPLIT[ds], {}).get(cond)
            if A is None:
                out.append(f'  {ds}, {label}: NOT RUN (see below).')
                continue
            out.append(f'  {ds}, {label} (ours vs paper, signed difference): {line(ds, cond, A)}.')
    cov = []
    for s in S:
        for c in S[s]:
            d = S[s][c]
            t1, t3 = d['T1']['primary'], d['T3']['primary']
            cov.append(f'{s}/{c}: T1 coverage {100 * t1["coverage"]:.1f} %, exact count {100 * t1["count_accuracy"]:.1f} %, '
                       f'0-speaker all-none {t1["zero_speaker_all_none"]}/{t1["zero_speaker_scenes"]}, slot misses '
                       f'{t1["slot_misses"]}, false alarms {t1["slot_false_alarms"]}, best-assignment az '
                       f'{f(d["T1"]["best_assignment"]["mae_az_deg"])}; T3 coverage {100 * t3["coverage"]:.1f} %; T2 non-yes/no '
                       f'{d["T2"]["not_yes_no"]}, yes/no recall {f(d["T2"]["recall_yes_pct"], 1)}/{f(d["T2"]["recall_no_pct"], 1)}; '
                       f'T4 none-target accuracy {f(d["T4"]["none_target_accuracy_pct"], 1)} % ({d["T4"]["none_targets"]}); '
                       f'WER > 3.0 filtered T3 {d["T3"]["wer"]["filtered_over_3"]}/{d["T3"]["wer"]["n"]}, '
                       f'T4 {d["T4"]["wer"]["filtered_over_3"]}/{d["T4"]["wer"]["n"]}')
    runs = []
    for p in sorted((O / 'eval').glob('*-run.json')):
        r = json.loads(p.read_text())
        runs.append(f'{r["condition"]}:{r["split"]} RTF batched {r["rtf_batched"]:.4f} (wall {r["batched_wall_sec"]:.0f} s for '
                    f'{r["audio_sec"]:.0f} s audio), single-stream {r["single_stream"]["rtf"]:.4f}, peak VRAM {r["peak_vram_gib"]:.2f} '
                    f'GiB allocated / {r["peak_vram_reserved_gib"]:.2f} reserved')
    print('\n'.join(out))
    print('COVERAGE:\n' + '\n'.join('  ' + c for c in cov))
    print('RUNS:\n' + '\n'.join('  ' + r for r in runs))
    print('AB: ' + json.dumps({s: {c: v['max_abs_diff'] for c, v in AB[s].items()} for s in AB}))


if __name__ == '__main__':
    main()
