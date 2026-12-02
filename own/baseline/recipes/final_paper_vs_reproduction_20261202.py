"""Final comprehensive table: every paper table/figure cell of the 8 baselines against our reproduction.

Inputs (read-only):
  master_evaluation.csv                          the Strict track (verdict code output, unchanged), models of the directive
  research_baseline/paper_faithful/*_20261202.csv paper-faithful track rows written by the 2026-12-02 workstreams
  research_baseline/paper_faithful/spatex_official_20261202.csv  SPATEX on the authors' released test sets
Output: research_baseline/paper_faithful/PAPER_VS_REPRODUCTION_20261202.csv
  column 'baseline' = the directive's model key (a PhaseCoder paper table also lists comparator models in 'model')
  abs_diff_A = ours_A - paper_value (signed, metric units) and rel_diff_A_percent, recomputed here for every row with two numbers
  column 'result_origin' (10-hour directive, 2026-12-02 10:00 KST): 'reused' = source file unchanged since commit dcfa171c6
  (start of the directive), 'new' = written or changed after it (determined with git, not typed)
  a source row's own 'condition' field (e.g. PhaseCoder RAW / GAIN) is kept by appending it to paper_condition and track,
  and its 'note' field (e.g. "training did not learn localization") is put in front of status
Usage: python3 recipes/final_paper_vs_reproduction_20261202.py
"""
import csv
import subprocess
from pathlib import Path

base = Path(__file__).resolve().parents[1]
PF = base / 'research_baseline/paper_faithful'
OUT = PF / 'PAPER_VS_REPRODUCTION_20261202.csv'
MODELS = ('community', 'diarizen', 'dixtral', 'dicow', 'nemotron', 'lseend', 'spatex', 'phasecoder')
COLUMNS = ['baseline', 'model', 'component', 'paper_table', 'paper_condition', 'dataset', 'split', 'metric', 'paper_value', 'ours_A',
           'ours_B', 'abs_diff_A', 'rel_diff_A_percent', 'track', 'status', 'official_checkpoint', 'official_dataset',
           'source_record', 'result_origin']
START = 'dcfa171c6'


def origin(path):
    rel = str(path.relative_to(base))
    tracked = subprocess.run(['git', '-C', str(base), 'cat-file', '-e', '%s:./%s' % (START, rel)], capture_output=True).returncode == 0
    same = subprocess.run(['git', '-C', str(base), 'diff', '--quiet', START, '--', rel]).returncode == 0
    return ('reused (unchanged since %s; not re-run in the 10-hour directive)' % START if tracked and same
            else 'new (10-hour directive, after %s)' % START)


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
                         source_record='master_evaluation.csv:' + r['condition_id'], result_origin=origin(base / 'master_evaluation.csv')))
    spatex = PF / 'spatex_official_20261202.csv'
    if spatex.is_file():
        for r in csv.DictReader(open(spatex)):
            d, rel = diffs(r['paper'], r['A'])
            rows.append(dict(baseline='spatex', model='spatex', component='variable-array epoch 85 (released)', paper_table=r['paper_table'],
                             paper_condition=r['condition'], dataset="SPATEX authors' released test sets (HF e644e84)",
                             split=r['subsets'], metric=r['metric'], paper_value=r['paper'], ours_A=r['A'], ours_B=r['B'],
                             abs_diff_A=d, rel_diff_A_percent=rel, track='PAPER_FAITHFUL', status='MEASURED',
                             official_checkpoint='yes', official_dataset='yes',
                             source_record='evidence/inputs/spatex-official-20261202.json', result_origin=origin(spatex)))
    for path in sorted(PF.glob('*_20261202.csv')):
        if path.name in (OUT.name, spatex.name, 'FINAL_MODEL_TABLE_20261202.csv'):
            continue
        key = path.name.split('_')[0]
        assert key in MODELS, path
        for r in csv.DictReader(open(path)):
            row = dict({k: r.get(k, '') for k in COLUMNS}, baseline=key, result_origin=origin(path))
            if r.get('condition'):
                row['paper_condition'] = '%s [%s]' % (row['paper_condition'], r['condition'])
                row['track'] = '%s [%s]' % (row['track'], r['condition'])
            if r.get('note'):
                row['status'] = '%s; %s' % (r['note'], row['status'])
            row['abs_diff_A'], row['rel_diff_A_percent'] = diffs(row['paper_value'], row['ours_A'])
            rows.append(row)
    with open(OUT, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    from collections import Counter
    print(Counter((r['baseline'], r['result_origin'].split(' ')[0]) for r in rows))
    print(len(rows), 'rows ->', OUT)


if __name__ == '__main__':
    main()
