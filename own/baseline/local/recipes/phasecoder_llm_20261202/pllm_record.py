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
    """12 values in COLS order from a scorer result (A or B) of one condition/split."""
    t1, t3 = sc['T1']['primary'], sc['T3']['primary']
    return [t1['mae_az_deg'], t1['mae_el_deg'], t1['mae_dist_m'], sc['T2']['accuracy_pct'],
            sc['T3']['wer']['wer_mean_pct'], sc['T3']['wer']['wer_median_pct'], t3['mae_az_deg'], t3['mae_el_deg'],
            t3['mae_dist_m'], sc['T4']['accuracy_pct'], sc['T4']['wer']['wer_mean_pct'], sc['T4']['wer']['wer_median_pct']]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


COMPONENT = {
    'sft': 'SUBSTITUTE spatial-audio LLM (NOT Gemma 3n): granite-speech-3.3-2b + frozen PhaseCoder-6M spatial tokens + projector '
           '+ LoRA, fine-tuned (reduced-scale retrain, registered end-of-stage-5 checkpoint)',
    'baseline': 'SUBSTITUTE LLM baseline (NOT Gemma 3n): granite-speech-3.3-2b as released, no spatial tokens, untuned',
}
SPLIT_NAME = {'Synthetic': 'synthetic test (test-clean speakers, held-out RIRs, 512 per task, seed 2026120203)',
              'RSL2019': 'RSL2019 QA from the dev population (512 per task; DiCoW reference transcripts)', 'All': 'all'}


def main():
    scores = {}
    for split in ('test', 'rsl'):
        for sc in ('A', 'B'):
            p = C.OUT / f'eval/score-{sc}-{split}.json'
            if p.exists():
                scores[(sc, split)] = json.loads(p.read_text())
    runs = {p.stem: json.loads(p.read_text()) for p in sorted((C.OUT / 'eval').glob('*-run.json'))}
    rows = []
    for (ds, row), pv in PAPER.items():
        cond = OURS_ROW.get(row)
        split = SPLIT.get(ds, '')
        sa = scores.get(('A', split), {}).get(cond) if cond else None
        sb = scores.get(('B', split), {}).get(cond) if cond else None
        va = values(sa) if sa else [None] * 12
        vb = values(sb) if sb else [None] * 12
        for k, (col, p, a, b) in enumerate(zip(COLS, pv, va, vb)):
            if cond is None:
                status, comp = 'NOT RUN: ' + WHY_NA[row], f'paper row "{row}" (not reproduced)'
            elif sa is None:
                status = (f'NOT RUN: {cond}:{split} evaluation missing (disk floor / not reached); command: '
                          f'bash scripts/run_eval.sh {cond}:{split}')
                comp = COMPONENT[cond]
            else:
                comp = COMPONENT[cond]
                status = 'MEASURED (SUBSTITUTE LLM, reduced-scale retrain)'
                if col.startswith(('T1 MAE', 'T3 MAE')):
                    loc = sa['T1' if col.startswith('T1') else 'T3']['primary']
                    status += f'; localization coverage {100 * loc["coverage"]:.1f} %'
                    if a is None:
                        status += ' - no localization output, MAE undefined'
                if col == 'T4 Acc (%)':
                    status += '; Task 4 accuracy = our attribution definition (the paper does not define it)'
                if ds == 'RSL2019' and 'WER' in col:
                    status += ('; PSEUDO-REFERENCE WER (reference metric, not comparable to the paper): references = DiCoW v3.3 '
                               'consensus transcripts (no Gemini, no TIMIT text)')
                if col.startswith('T3 WER') or col.startswith('T4 WER'):
                    w = sa['T3' if col.startswith('T3') else 'T4']['wer']
                    status += f'; {w["filtered_over_3"]} of {w["n"]} outputs with WER > 3.0 filtered'
            rows.append(dict(
                model='PhaseCoder spatial-audio LLM', component=comp, paper_table='Table 3 (arXiv v2 tab:main-results)',
                paper_condition=row, dataset=ds, split=SPLIT_NAME[ds], metric=col,
                paper_value='' if p is None else p, ours_A='' if a is None else round(a, 4), ours_B='' if b is None else round(b, 4),
                abs_diff_A='' if (a is None or p is None) else round(abs(a - p), 4),
                rel_diff_A_percent='' if (a is None or p in (None, 0, 0.0)) else round(100 * (a - p) / p, 2),
                track=(('SUBSTITUTE LLM, reduced-scale retrain' + ('; pseudo-reference WER (reference metric, not comparable to '
                        'the paper)' if (ds == 'RSL2019' and 'WER' in col) else '')) if cond else ''),
                status=status, official_checkpoint='no (Gemma 3n licence HTTP 403; projector/LoRA unreleased)' if cond else '',
                official_dataset='no (QA sets unreleased; regenerated by the registered procedure)' if cond else '',
                source_record=(f'.artifacts/outputs/phasecoder-llm-20261202/eval/score-A-{split}.json' if cond else
                               '.artifacts/docs/phasecoder-v2-source.tar.gz (example_paper.tex tab:main-results)')))
    csv_path = PKG / 'research_baseline/paper_faithful/phasecoder_llm_20261202.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ev = dict(
        title="PhaseCoder spatial-audio LLM - SUBSTITUTE LLM system (not PhaseCoder's Gemma system), reduced-scale retrain",
        track='SUBSTITUTE LLM, reduced-scale retrain', official_gemma_system='BLOCKED (google/gemma-3n-E4B-it HTTP 403)',
        outputs=str(C.OUT), csv=str(csv_path.relative_to(PKG)), csv_sha256=sha(csv_path), csv_rows=len(rows),
        scores_A={s: scores[('A', s)] for s in ('test', 'rsl') if ('A', s) in scores},
        scores_B={s: scores[('B', s)] for s in ('test', 'rsl') if ('B', s) in scores},
        independent_check={s: json.loads((C.OUT / f'eval/score-AB-{s}.json').read_text())
                           for s in ('test', 'rsl') if (C.OUT / f'eval/score-AB-{s}.json').exists()},
        eval_runs={k: {kk: vv for kk, vv in v.items() if kk != 'single_stream'} | {'single_stream_rtf': v['single_stream']['rtf'],
                                                                                    'single_stream_mean_sec': v['single_stream']['mean_sec']}
                   for k, v in runs.items()},
        eval_outputs_sha256={p.name: sha(p) for p in sorted((C.OUT / 'eval').glob('*.jsonl'))},
        training=dict(plan=json.loads((C.OUT / 'plan.json').read_text()),
                      log_sha256=sha(C.OUT / 'logs/train.jsonl'),
                      events=[json.loads(l) for l in (C.OUT / 'logs/train.jsonl').read_text().splitlines()
                              if '"event": "step"' not in l],
                      checkpoint_sha256=sha(C.OUT / 'ckpt/resume.pt')),
        data=json.loads((C.OUT / 'data/specs-stats.json').read_text()),
        rsl=json.loads((C.OUT / 'data/rsl-transcripts.json').read_text()) if (C.OUT / 'data/rsl-transcripts.json').exists() else None,
        checks={p.name: json.loads(p.read_text()) for p in sorted((C.OUT / 'checks').glob('*.json'))},
        cpu_vs_gpu_encoder=(C.OUT / 'checks/cpu-vs-gpu-encoder.txt').read_text(),
    )
    ev['rsl2019_wer_label'] = ('pseudo-reference WER (reference metric, not comparable to the paper): RSL2019 references are '
                               'DiCoW v3.3 per-phrase-index consensus transcripts, not the paper\'s Gemini + TIMIT-phrase references; '
                               'applies to T3 and T4 WER (mean and median) of both conditions on the RSL2019 split')
    for sc in ('A', 'B'):
        k = 'scores_' + sc
        for cond, d in ev.get(k, {}).get('rsl', {}).items():
            for t in ('T3', 'T4'):
                if t in d and 'wer' in d[t]:
                    d[t]['wer']['label'] = 'pseudo-reference WER (reference metric, not comparable to the paper)'
    extra = C.OUT / 'record-extra.json'
    if extra.exists():
        ev.update(json.loads(extra.read_text()))
    out = PKG / 'evidence/inputs/phasecoder-llm-20261202.json'
    out.write_text(json.dumps(ev, indent=1))
    print(json.dumps(dict(csv=str(csv_path), rows=len(rows), evidence=str(out), evidence_sha256=sha(out))))


if __name__ == '__main__':
    main()
