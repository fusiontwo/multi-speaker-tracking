"""SPATEX: every recovered-seed 500-scene run against the golden reference, the authors' first-release per-scene results
(commit 9f9f2b5, results/per_scene/pact_full/<subset>.csv), scene by scene and metric by metric.

    python3 tools/spatex_golden_compare.py

For each run found under outputs/spatex-recovered-seed/table-*/<subset>/500 the tool reports, per metric:
- the means (ours and the authors') and the mean difference;
- the median, 95th percentile and maximum absolute per-scene difference;
- the number of scenes within 0.01 and 0.1 of the authors' value, and the number exactly equal (float32 text);
- the scene with the largest difference.
It also checks that the valid-microphone count of every scene matches. Writes evidence/inputs/spatex-golden-comparison.json.
"""
import csv
import io
import json
from pathlib import Path
import statistics
import subprocess

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'src/spatex'
METRICS = {'reference_scale_invariant_signal_noise_ratio_i': 'SI-SNRi', 'reference_signal_noise_ratio_i': 'SNRi', 'pesq_nb': 'PESQ',
           'stoi': 'STOI', 'delta_IPD_mean': 'dIPD', 'delta_ITD_gccphat_mean': 'dITD', 'delta_ILD_mean': 'dILD'}
result = dict(golden='src/spatex@9f9f2b5:results/per_scene/pact_full/<subset>.csv', runs={})
for table in sorted((root/'outputs/spatex-recovered-seed').glob('table-*/*/500')):
    subset = table.parent.name
    ours_csv = table/'per_scene/seg_2s'/subset/'spatex_variable/per_sample.csv'
    if not ours_csv.is_file():
        continue
    golden = list(csv.DictReader(io.StringIO(subprocess.check_output(
        ['git', '-C', str(source), 'show', f'9f9f2b5:results/per_scene/pact_full/{subset}.csv'], text=True))))
    ours = list(csv.DictReader(ours_csv.open()))
    assert len(golden) == len(ours) == 500
    # scene to scene by ID, not by position (audit/notready/FINDINGS.md S4)
    assert [g['sample_id'] for g in golden] == [str(o['sample_id']).zfill(6) for o in ours], 'scene IDs differ or are in another order'
    entry = dict(scenes=500, valid_mics_equal=sum(g['n_valid_mics'] == o['n_valid_mics'] for g, o in zip(golden, ours)), metrics={})
    for column, name in METRICS.items():
        if column not in ours[0]:
            continue
        g = [float(r[column]) for r in golden]
        o = [float(r[column]) for r in ours]
        d = [b - a for a, b in zip(g, o)]
        ad = sorted(abs(x) for x in d)
        worst = max(range(500), key=lambda i: abs(d[i]))
        entry['metrics'][name] = dict(ours_mean=statistics.mean(o), golden_mean=statistics.mean(g), mean_difference=statistics.mean(d),
                                      median_abs=statistics.median(ad), p95_abs=ad[int(0.95*500)], max_abs=ad[-1], worst_scene=golden[worst]['sample_id'],
                                      within_0_01=sum(x <= 0.01 for x in ad), within_0_1=sum(x <= 0.1 for x in ad),
                                      exact=sum(a == b for a, b in zip((r[column] for r in golden), (r[column] for r in ours))))
    command = json.loads((table/'command.json').read_bytes())
    entry['run'] = {k: command[k] for k in ('device', 'torch', 'source_commit', 'checkpoint_sha256', 'input_hash_manifest', 'configuration_sha256')}
    entry['run']['eval_batch_size'] = len(json.loads(sorted((table/'batches').glob('*.json'))[0].read_bytes())['ids'])
    reference = root/'outputs/spatex-recovered-seed/table-default-batch-cuda'/subset/'500'/ours_csv.relative_to(table)
    if reference.is_file() and table.parent.parent.name != 'table-default-batch-cuda':
        official = list(csv.DictReader(reference.open()))
        entry['against_official_default_run'] = {
            name: dict(mean_difference=statistics.mean(float(o[c]) - float(r[c]) for o, r in zip(ours, official)),
                       scenes_differing_above_1e_4=sum(abs(float(o[c]) - float(r[c])) > 1e-4 for o, r in zip(ours, official)))
            for c, name in METRICS.items() if c in ours[0]}
    result['runs'][str(table.relative_to(root/'outputs'))] = entry
    print(table.relative_to(root/'outputs'), entry['run']['device'], 'batch', entry['run']['eval_batch_size'], 'mics equal', entry['valid_mics_equal'],
          '  '.join(f"{n} {m['ours_mean']:.4f}/{m['golden_mean']:.4f} med|d| {m['median_abs']:.4f} max {m['max_abs']:.3f}" for n, m in entry['metrics'].items()))
result['note'] = ('The official evaluation (src/training/eval.py:145-147) runs the model under float16 autocast only on CUDA (use_amp defaults to '
                  'True); on CPU it runs in float32. The released configuration sets eval_batch_size 8. "table-default-batch-cuda" is that '
                  'official default; "table-cuda" uses eval batch 2 and "table-default-batch-cpu" is the float32 path.')
(base/'evidence/inputs/spatex-golden-comparison.json').write_text(json.dumps(result, indent=1)+'\n')
