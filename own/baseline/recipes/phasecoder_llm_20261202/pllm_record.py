"""PLLM record: evidence/inputs/phasecoder-llm-20261202.json and research_baseline/paper_faithful/phasecoder_llm_20261202.csv.

One CSV row per cell of the paper's LLM table (arXiv v2 tab:main-results, example_paper.tex L400-498). Our values exist only for
the "Gemma SFT (Ours)" row (= our fine-tuned SUBSTITUTE) and the "Gemma (Baseline)" row (= the untuned SUBSTITUTE); every other
row is listed with ours = NA and the reason. Track label: "SUBSTITUTE LLM, reduced-scale retrain".
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402

PKG = Path('/home/yereum/proj/multi-speaker/own/baseline')
COLS = ['T1 MAE Az (deg)', 'T1 MAE Elev (deg)', 'T1 MAE Dist (m)', 'T2 Acc (%)', 'T3 WER mean (%)', 'T3 WER median (%)',
        'T3 MAE Az (deg)', 'T3 MAE Elev (deg)', 'T3 MAE Dist (m)', 'T4 Acc (%)', 'T4 WER mean (%)', 'T4 WER median (%)']
NA = None
PAPER = {  # (dataset, row) -> 12 values in COLS order; None = '--' in the paper
    ('Synthetic', 'Gemma SFT (Ours)'): [4.75, 3.15, 0.75, 76.76, 10.63, 0.0, 5.25, 3.32, 0.73, 44.92, 8.77, 0.0],
    ('Synthetic', 'PhaseCoder'): [3.08, 2.05, 0.71, NA, NA, NA, 3.09, 2.05, 0.71, NA, NA, NA],
    ('Synthetic', 'Gemma (2-stage)'): [55.32, 37.13, 0.81, 57.61, 60.42, 85.71, 55.20, 33.51, 0.85, 35.74, 48.49, 54.17],
    ('Synthetic', 'Gemma (Baseline)'): [74.28, 83.87, 1.45, 48.44, 6.40, 0.0, 89.38, 38.25, 1.48, 39.65, 23.71, 8.33],
    ('Synthetic', 'Gemini (Baseline)'): [91.83, 36.37, 1.44, 47.85, 8.91, 0.0, 89.85, 37.12, 1.49, 40.63, 5.20, 0.0],
    ('RSL2019', 'Gemma SFT (Ours)'): [11.92, 8.68, 1.28, 73.83, 51.80, 42.86, 20.11, 10.05, 1.51, 52.73, 48.41, 42.86],
    ('RSL2019', 'PhaseCoder'): [5.53, 4.22, 1.05, NA, NA, NA, 5.53, 4.22, 1.05, NA, NA, NA],
    ('RSL2019', 'Gemma (2-stage)'): [54.26, 57.76, 1.12, 0.88, 36.50, 100.0, 36.49, 16.98, 0.86, 34.18, 70.23, 57.14],
    ('RSL2019', 'Gemma (Baseline)'): [91.65, 66.18, 1.05, 53.91, 30.55, 16.67, 90.09, 13.47, 1.32, 38.09, 42.90, 35.41],
    ('RSL2019', 'Gemini (Baseline)'): [91.06, 14.60, 1.16, 47.85, 29.96, 16.67, 87.54, 14.16, 1.31, 31.45, 27.50, 16.67],
    ('All', 'Random Chance'): [90.00, 60.00, 2.00, 50.00, 100.0, 100.0, 90.00, 60.00, 2.00, 33.00, 100.0, 100.0],
}
OURS_ROW = {'Gemma SFT (Ours)': 'sft', 'Gemma (Baseline)': 'baseline'}
SPLIT = {'Synthetic': 'test', 'RSL2019': 'rsl'}
WHY_NA = {'PhaseCoder': 'encoder-only row: not part of the LLM track (encoder results are reported separately, never mixed)',
          'Gemma (2-stage)': 'not run: zero-shot cascade with Gemma (licence 403); no substitute cascade registered',
          'Gemini (Baseline)': 'not run: Gemini 3 Flash is a paid external service',
          'Random Chance': 'paper reference row, not a model'}


def values(sc):
    """12 values in COLS order from a scorer-A result of one condition/split."""
    t1, t3 = sc['T1']['primary'], sc['T3']['primary']
    return [t1['mae_az_deg'], t1['mae_el_deg'], t1['mae_dist_m'], sc['T2']['accuracy_pct'],
            sc['T3']['wer']['wer_mean_pct'], sc['T3']['wer']['wer_median_pct'], t3['mae_az_deg'], t3['mae_el_deg'],
            t3['mae_dist_m'], sc['T4']['accuracy_pct'], sc['T4']['wer']['wer_mean_pct'], sc['T4']['wer']['wer_median_pct']]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    scores = {}
    for split in ('test', 'rsl'):
        p = C.OUT / f'eval/score-A-{split}.json'
        if p.exists():
            scores[split] = json.loads(p.read_text())
    rows = []
    for (ds, row), pv in PAPER.items():
        cond = OURS_ROW.get(row)
        sc = scores.get(SPLIT.get(ds, ''), {}).get(cond) if cond else None
        ov = values(sc) if sc else [None] * 12
        for col, p, o in zip(COLS, pv, ov):
            note = ''
            if cond is None:
                note = WHY_NA[row]
            elif sc is None:
                note = f'not evaluated ({SPLIT[ds]} split missing)'
            rows.append(dict(dataset=ds, paper_row=row, column=col, paper_value='' if p is None else p,
                             ours_condition=('SFT (fine-tuned substitute)' if cond == 'sft' else
                                             'untuned substitute (baseline)' if cond == 'baseline' else ''),
                             ours='' if o is None else round(o, 4),
                             abs_diff='' if (o is None or p is None) else round(abs(o - p), 4),
                             track='SUBSTITUTE LLM, reduced-scale retrain' if cond else '', note=note))
    csv_path = PKG / 'research_baseline/paper_faithful/phasecoder_llm_20261202.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ev = dict(
        title='PhaseCoder spatial-audio LLM - SUBSTITUTE LLM system (not PhaseCoder\'s Gemma system), reduced-scale retrain',
        track='SUBSTITUTE LLM, reduced-scale retrain', official_gemma_system='BLOCKED (google/gemma-3n-E4B-it HTTP 403)',
        outputs=str(C.OUT), csv=str(csv_path.relative_to(PKG)), csv_sha256=sha(csv_path), csv_rows=len(rows),
        scores={k: v for k, v in scores.items()},
        independent_check={s: json.loads((C.OUT / f'eval/score-AB-{s}.json').read_text())
                           for s in ('test', 'rsl') if (C.OUT / f'eval/score-AB-{s}.json').exists()},
        runs={p.stem: json.loads(p.read_text()) for p in sorted((C.OUT / 'eval').glob('*-run.json'))},
        training=dict(plan=json.loads((C.OUT / 'plan.json').read_text()),
                      log_sha256=sha(C.OUT / 'logs/train.jsonl') if (C.OUT / 'logs/train.jsonl').exists() else None),
        data=json.loads((C.OUT / 'data/specs-stats.json').read_text()),
        rsl=json.loads((C.OUT / 'data/rsl-transcripts.json').read_text()) if (C.OUT / 'data/rsl-transcripts.json').exists() else None,
        checks={p.name: json.loads(p.read_text()) for p in sorted((C.OUT / 'checks').glob('*.json'))},
    )
    extra = C.OUT / 'record-extra.json'
    if extra.exists():
        ev.update(json.loads(extra.read_text()))
    out = PKG / 'evidence/inputs/phasecoder-llm-20261202.json'
    out.write_text(json.dumps(ev, indent=1))
    print(json.dumps(dict(csv=str(csv_path), rows=len(rows), evidence=str(out))))


if __name__ == '__main__':
    main()
