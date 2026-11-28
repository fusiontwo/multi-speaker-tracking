"""Print the variant table (markdown) from results/rescore.json and results/input_variant.json."""
import json, sys
from pathlib import Path
R = Path(sys.argv[1])
d = json.loads((R / 'rescore.json').read_text())
names = list(d['splits']['test']['variants'])
print('| variant | AMI eval (test) | AMI dev |')
print('|---|---|---|')
for n in names:
    t = d['splits']['test']['variants'][n]['DER']; v = d['splits']['dev']['variants'][n]['DER']
    print(f'| {n} | {t:.5f} | {v:.5f} |')
iv = R / 'input_variant.json'
if iv.exists():
    e = json.loads(iv.read_text())
    for k in ('R0', 'P100', 'F10', 'F100'):
        print(f"| X_{k} upstream-SoX input (only the 8 kHz conversion changed) | {e['test'][k]['DER']:.5f} | {e['dev'][k]['DER']:.5f} |")
    print(f"| (changed decisions vs scored input) | {e['test']['changed_decisions_vs_scored']}/{e['test']['decisions']} | {e['dev']['changed_decisions_vs_scored']}/{e['dev']['decisions']} |")
for s in ('test', 'dev'):
    S = d['splits'][s]
    print(s, {k: S[k] for k in ('threshold_path_mismatch_decisions', 'independent_h5_identical', 'independent_sad_h5_identical', 'stored_sad_decisions_equal_sad_func_at_100ms', 'recordings')},
          'stored', S['stored_score_json']['DER_percent'], S['stored_oracle_score_json']['DER_percent'])
    for k in ('R0_metrics_collar0_median1 (README AMI setting; what our run scored)', 'P100_test_step_preliminary_DER (100 ms, labels T[::10], PIT-BCE perm over first n_spk outputs)', 'F100_count_100ms_hungarian (labels T[::10])', 'F10_count_10ms_hungarian (should equal R0)'):
        print('  ', k[:5], {kk: vv for kk, vv in S['variants'][k].items() if kk != 'DER'})
