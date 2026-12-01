"""Final comprehensive table: every paper table/figure cell of the 8 baselines against our reproduction.

Inputs (read-only):
  master_evaluation.csv                          the Strict track (verdict code output, unchanged), models of the directive
  research_baseline/paper_faithful/*_20261202.csv paper-faithful track rows written by the 2026-12-02 workstreams
  research_baseline/paper_faithful/spatex_official_20261202.csv  SPATEX on the authors' released test sets
Output: research_baseline/paper_faithful/PAPER_VS_REPRODUCTION_20261202.csv
  column 'baseline' = the directive's model key (a PhaseCoder paper table also lists comparator models in 'model')
Usage: python3 recipes/final_paper_vs_reproduction_20261202.py
"""
import csv
from pathlib import Path

base = Path(__file__).resolve().parents[1]
PF = base / 'research_baseline/paper_faithful'
OUT = PF / 'PAPER_VS_REPRODUCTION_20261202.csv'
MODELS = ('community', 'diarizen', 'dixtral', 'dicow', 'nemotron', 'lseend', 'spatex', 'phasecoder')
COLUMNS = ['baseline', 'model', 'component', 'paper_table', 'paper_condition', 'dataset', 'split', 'metric', 'paper_value', 'ours_A',
           'ours_B', 'abs_diff_A', 'rel_diff_A_percent', 'track', 'status', 'official_checkpoint', 'official_dataset',
           'source_record']


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def diffs(paper, a):
    p, v = num(paper), num(a)
    if p is None or v is None:
        return '', ''
    return '%.6g' % (v - p), ('%.4g' % (100 * (v - p) / p) if p else '')


def main():
    rows = []
    for r in csv.DictReader(open(base / 'master_evaluation.csv')):
        if r['model'] not in MODELS:
            continue
        d, rel = diffs(r['published_score'], r['environment_a_score'])
        rows.append(dict(baseline=r['model'], model=r['model'], component=r['checkpoint_key'], paper_table=r['paper_table'],
                         paper_condition=r['evaluation_condition'], dataset=r['dataset'], split=r['split'], metric=r['metric'],
                         paper_value=r['published_score'], ours_A=r['environment_a_score'], ours_B=r['environment_b_score'],
                         abs_diff_A=d, rel_diff_A_percent=rel, track='STRICT (master_evaluation.csv)', status=r['status'],
                         official_checkpoint='see master', official_dataset='see master',
                         source_record='master_evaluation.csv:' + r['condition_id']))
    spatex = PF / 'spatex_official_20261202.csv'
    if spatex.is_file():
        for r in csv.DictReader(open(spatex)):
            d, rel = diffs(r['paper'], r['A'])
            rows.append(dict(baseline='spatex', model='spatex', component='variable-array epoch 85 (released)', paper_table=r['paper_table'],
                             paper_condition=r['condition'], dataset="SPATEX authors' released test sets (HF e644e84)",
                             split=r['subsets'], metric=r['metric'], paper_value=r['paper'], ours_A=r['A'], ours_B=r['B'],
                             abs_diff_A=d, rel_diff_A_percent=rel, track='PAPER_FAITHFUL', status='MEASURED',
                             official_checkpoint='yes', official_dataset='yes',
                             source_record='evidence/inputs/spatex-official-20261202.json'))
    for path in sorted(PF.glob('*_20261202.csv')):
        if path.name in (OUT.name, spatex.name, 'FINAL_MODEL_TABLE_20261202.csv'):
            continue
        key = path.name.split('_')[0]
        assert key in MODELS, path
        for r in csv.DictReader(open(path)):
            rows.append(dict({k: r.get(k, '') for k in COLUMNS}, baseline=key))
    with open(OUT, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'rows ->', OUT)


if __name__ == '__main__':
    main()
