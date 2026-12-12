"""SPATEX on the authors' released test sets (PROTOCOL.md "Registered 2026-12-02 01:42 KST"): collect A/B results.

Writes evidence/inputs/spatex-official-20261202.json and research_baseline/paper_faithful/spatex_official_20261202.csv:
per subset and installation the official evaluator tables and DOA-preservation summaries, the paper-condition mapping
(9-10 = 9ch_* + 10ch_* pooled over scenes), paper differences, A vs B, and a per-scene comparison against the authors'
archived per-scene exports of the same checkpoint (src/spatex@9f9f2b5:results/per_scene/pact_full/*.csv, Figure 2 signed
offsets). Read-only on everything else; changes no verdict code.
Usage: python3 recipes/spatex_official_20261202_collect.py
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

base = Path(__file__).resolve().parents[1]
R = (base / '.artifacts').resolve()
tree = R / 'src/spatex'
O = R / 'outputs/spatex-official-20261202'
DATA = R / 'data/spatex-official-testsets-e644e84'
RECORD = base / 'evidence/inputs/spatex-official-20261202.json'
TABLE = base / 'research_baseline/paper_faithful/spatex_official_20261202.csv'
CHECKPOINT = tree / 'checkpoints/spatex_variable.pt'
CHECKPOINT_SHA256 = '99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815'
AUTHOR_COMMIT = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'
SUBSETS = ('1_4ch_fixed', '3_var_match', '4_var_unmatch', '9ch_match', '9ch_unmatch', '10ch_match', '10ch_unmatch')
EXPERIMENT = {'9ch_match': 'spatex_variable_budget9', '9ch_unmatch': 'spatex_variable_budget9',
              '10ch_match': 'spatex_variable_budget10', '10ch_unmatch': 'spatex_variable_budget10'}
DOA_RUNS = [(s, 0) for s in SUBSETS] + [('1_4ch_fixed', o) for o in (-5, 5, -10, 10, -15, 15)]
INSTALLATIONS = {'A': R / 'env/spatex-gpu/bin/python', 'B': R / 'env/spatex-gpu-b/bin/python'}
SIGNAL = ('reference_scale_invariant_signal_noise_ratio_i', 'reference_signal_noise_ratio_i', 'pesq_nb', 'stoi',
          'delta_IPD_mean', 'delta_ITD_gccphat_mean', 'delta_ILD_mean')


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def experiment(subset):
    return EXPERIMENT.get(subset, 'spatex_variable')


def table(E, subset):
    """Row of the official evaluator's subset table, header checked."""
    path = E / 'run_testsets' / (subset + '.txt')
    lines = path.read_text().splitlines()
    assert lines[1] == '# Testset: %s' % (O / 'Testset/seg_2s' / subset) and lines[2] == '# Samples: 500', lines[:3]
    rows = [l.split() for l in lines if l and not l.startswith('#')]
    header, values = rows[0], [r for r in rows[1:] if r[0] == experiment(subset)]
    assert len(values) == 1 and header[0] == 'model'
    return {k: float(v) for k, v in zip(header[1:], values[0][1:])}


def per_scene(E, subset):
    path = E / 'per_scene/seg_2s' / subset / experiment(subset) / 'per_sample.csv'
    rows = list(csv.DictReader(open(path)))
    assert sorted(r['sample_id'] for r in rows) == ['%06d' % i for i in range(500)], path
    expected_ckpt = tree / 'experiments' / experiment(subset) / '85.pt'
    assert all(Path(r['checkpoint']) == expected_ckpt for r in rows)
    return {r['sample_id']: r for r in rows}, sha(path)


def doa_run(E, subset, offset, python):
    dest = E / ('doa-%s' % subset) / ('offset-%+d' % offset)
    result = dest / 'spatex_variable' / subset
    manifest = read(result / 'manifest.json')
    assert manifest['num_samples'] == 500 and manifest['offsets_deg'] == [float(offset)]
    assert manifest['estimator'] == 'srp_phat' and manifest['signal_metric_scope'] == 'reference_channel_0'
    assert manifest['use_amp'] is False and Path(manifest['testset']).resolve() == (O / 'Testset/seg_2s' / subset).resolve()
    assert Path(manifest['checkpoint']) == CHECKPOINT and manifest['checkpoint_epoch'] == 85
    assert Path(manifest['label_cache']) == E / ('doa-%s' % subset) / 'labels.csv'
    items = list(csv.DictReader(open(result / 'per_sample.csv')))
    summary, = list(csv.DictReader(open(result / 'summary.csv')))
    assert sorted(r['sample_id'] for r in items) == ['%06d' % i for i in range(500)]
    assert all(float(r['doa_offset_deg']) == offset and r['subset'] == subset for r in items)
    log = Path(str(dest) + '.log').read_text()
    assert 'Traceback' not in log
    budget = 9 if subset.startswith('9ch') else 10 if subset.startswith('10ch') else 8
    command = Path(str(dest) + '.command').read_text().split()
    assert command == ['cwd=%s' % tree, 'python=%s' % python, 'subset=%s' % subset, 'offset=%d' % offset,
                       'max_n_mics=%d' % budget], command
    valid = [r for r in items if r['label_valid_estimation'] == 'True' and r['output_valid_estimation'] == 'True']
    drift = [float(r['doa_drift_deg']) for r in valid]
    values = dict(SI_SNRi_dB=statistics.mean(float(r['reference_scale_invariant_signal_noise_ratio_i']) for r in items),
                  DOA_drift_deg=statistics.mean(drift), Pres_at_5_percent=100 * sum(d <= 5. for d in drift) / len(drift),
                  output_DOA_error_deg=statistics.mean(float(r['output_doa_error_deg']) for r in valid),
                  label_DOA_error_deg=statistics.mean(float(r['label_doa_error_deg']) for r in valid))
    assert int(summary['n_samples']) == 500 and int(summary['n_valid']) == len(valid)
    assert math.isclose(values['SI_SNRi_dB'], float(summary['reference_scale_invariant_signal_noise_ratio_i']), abs_tol=1e-8)
    assert math.isclose(values['DOA_drift_deg'], float(summary['mean_doa_drift_deg']), abs_tol=1e-8)
    assert math.isclose(values['Pres_at_5_percent'] / 100, float(summary['pres_at_5deg']), abs_tol=1e-12)
    return dict(values=values, valid_scenes=len(valid), items=items,
                per_sample_sha256=sha(result / 'per_sample.csv'), summary_sha256=sha(result / 'summary.csv'))


def pooled_doa(runs):
    items = [r for run in runs for r in run['items']]
    valid = [r for r in items if r['label_valid_estimation'] == 'True' and r['output_valid_estimation'] == 'True']
    drift = [float(r['doa_drift_deg']) for r in valid]
    return dict(SI_SNRi_dB=statistics.mean(float(r['reference_scale_invariant_signal_noise_ratio_i']) for r in items),
                DOA_drift_deg=statistics.mean(drift), Pres_at_5_percent=100 * sum(d <= 5. for d in drift) / len(drift),
                output_DOA_error_deg=statistics.mean(float(r['output_doa_error_deg']) for r in valid),
                valid_scenes=len(valid), scenes=len(items))


def author_scenes(subset):
    blob = subprocess.check_output(['git', '-C', str(tree), 'show',
                                    '%s:results/per_scene/pact_full/%s.csv' % (AUTHOR_COMMIT, subset)])
    rows = list(csv.DictReader(io.StringIO(blob.decode())))
    assert len(rows) == 500
    return {r['sample_id']: r for r in rows}, hashlib.sha256(blob).hexdigest()


def compare_scenes(ours, authors):
    out = {}
    for metric in SIGNAL:
        d = [float(ours[k][metric]) - float(authors[k][metric]) for k in sorted(authors)]
        a = sorted(abs(x) for x in d)
        out[metric] = dict(mean_signed=statistics.mean(d), mean_abs=statistics.mean(a), median_abs=a[len(a) // 2],
                           p95_abs=a[int(0.95 * len(a))], max_abs=a[-1], exact_equal=sum(x == 0 for x in d),
                           ours_mean=statistics.mean(float(ours[k][metric]) for k in authors),
                           authors_mean=statistics.mean(float(authors[k][metric]) for k in authors))
    mics = sum(int(float(ours[k]['n_valid_mics'])) == int(authors[k]['n_valid_mics']) for k in authors)
    out['n_valid_mics_equal'] = mics
    return out


def main():
    started = time.strftime('%Y-%m-%d %H:%M:%S')
    assert sha(CHECKPOINT) == CHECKPOINT_SHA256
    record = dict(created=started, registration='PROTOCOL.md "Registered 2026-12-02 01:42 KST" (+ 01:45 amendment)',
                  dataset=dict(hub='Heiheihaha17/SPATEX-testsets', revision='e644e8496c99e74b259bc01e1f098553ae0d0ef9',
                               licence='CC BY 4.0', files_sha256_list=str(DATA / 'files.sha256'),
                               files_sha256_list_sha256=sha(DATA / 'files.sha256'), scenes=3500, wavs=10500),
                  official_tree=dict(commit=subprocess.check_output(['git', '-C', str(tree), 'rev-parse', 'HEAD']).decode().strip(),
                                     clean=subprocess.run(['git', '-C', str(tree), 'diff', '--quiet', 'HEAD'], check=False).returncode == 0),
                  checkpoint=dict(path=str(CHECKPOINT), sha256=CHECKPOINT_SHA256, epoch=85),
                  installations={})
    inst = {}
    for name, python in INSTALLATIONS.items():
        E = O / ('eval-' + name)
        tables = {s: table(E, s) for s in SUBSETS}
        scenes = {s: per_scene(E, s) for s in SUBSETS}
        for s in SUBSETS:  # the per-scene export averages to the evaluator's table
            for m in SIGNAL:
                mean = statistics.mean(float(r[m]) for r in scenes[s][0].values())
                assert math.isclose(mean, tables[s][m], rel_tol=1e-5, abs_tol=1e-5), (name, s, m, mean, tables[s][m])
        doa = {'%s %+d' % (s, o): doa_run(E, s, o, python) for s, o in DOA_RUNS}
        inst[name] = dict(tables=tables, scenes=scenes, doa=doa)
        record['installations'][name] = dict(
            python=str(python), cuda_check=(E / 'cuda-check.txt').read_text().strip(), tables=tables,
            per_scene_sha256={s: scenes[s][1] for s in SUBSETS},
            doa={k: dict(values=v['values'], valid_scenes=v['valid_scenes'], per_sample_sha256=v['per_sample_sha256'])
                 for k, v in doa.items()})

    def pooled_signal(name, subsets, metric):
        rows = [r for s in subsets for r in inst[name]['scenes'][s][0].values()]
        return statistics.mean(float(r[metric]) for r in rows)

    master = {(r['condition_id'], r['metric']): r for r in csv.DictReader(open(base / 'master_evaluation.csv'))
              if r['model'] == 'spatex'}
    plan = [
        ('spatex-17bb419231e73579', '4ch fixed', ['1_4ch_fixed'], {
            'reference_scale_invariant_signal_noise_ratio_i': ('signal', 'reference_scale_invariant_signal_noise_ratio_i'),
            'delta_IPD_mean': ('signal', 'delta_IPD_mean'), 'delta_ITD_gccphat_mean': ('signal', 'delta_ITD_gccphat_mean'),
            'Figure2_reference_SI_SNRi_dB': ('doa', 'SI_SNRi_dB', (0,)), 'DOA_drift_deg': ('doa', 'DOA_drift_deg', (0,))}),
        ('spatex-6d9b1c1a7c521169', '2-8 matched', ['3_var_match'], {
            **{m: ('signal', m) for m in SIGNAL},
            'DOA_drift_deg': ('doa', 'DOA_drift_deg', (0,)), 'Pres_at_5_percent': ('doa', 'Pres_at_5_percent', (0,))}),
        ('spatex-7a259e3093466a82', '2-8 unmatched', ['4_var_unmatch'], {
            'reference_scale_invariant_signal_noise_ratio_i': ('signal', 'reference_scale_invariant_signal_noise_ratio_i')}),
        ('spatex-74e9e8946e2c56db', '9-10 matched', ['9ch_match', '10ch_match'], {
            'reference_scale_invariant_signal_noise_ratio_i': ('signal', 'reference_scale_invariant_signal_noise_ratio_i')}),
        ('spatex-67e21df4a4aa6a37', '9-10 unmatched', ['9ch_unmatch', '10ch_unmatch'], {
            **{m: ('signal', m) for m in SIGNAL},
            'DOA_drift_deg': ('doa', 'DOA_drift_deg', (0,)), 'Pres_at_5_percent': ('doa', 'Pres_at_5_percent', (0,))}),
    ] + [(cid, 'cue error %d deg' % m, ['1_4ch_fixed'], {
            'reference_scale_invariant_signal_noise_ratio_i': ('doa', 'SI_SNRi_dB', (-m, m)),
            'DOA_drift_deg': ('doa', 'DOA_drift_deg', (-m, m))})
         for cid, m in (('spatex-18c7b341d8772d86', 5), ('spatex-48b93757a3b2f5aa', 10), ('spatex-1ae8bb6c607b5a19', 15))]
    conditions, csv_rows = [], []
    for cid, label, subsets, metrics in plan:
        rows = []
        for metric, source in metrics.items():
            paper_row = master[(cid, metric)]
            paper = float(paper_row['published_score'])
            values = {}
            for name in INSTALLATIONS:
                if source[0] == 'signal':
                    values[name] = pooled_signal(name, subsets, source[1])
                else:
                    runs = [inst[name]['doa']['%s %+d' % (s, o)] for s in subsets for o in source[2]]
                    if len(source[2]) == 2:  # cue error: mean of the two signed offsets
                        values[name] = statistics.mean(r['values'][source[1]] for r in runs)
                    else:
                        values[name] = pooled_doa(runs)[source[1]]
            tol = paper_row['allowed_tolerance']
            row = dict(condition_id=cid, condition=label, paper_table=paper_row['paper_table'], metric=metric,
                       subsets='+'.join(subsets), paper=paper, A=values['A'], B=values['B'],
                       diff_A=values['A'] - paper, rel_diff_A_percent=100 * (values['A'] - paper) / paper if paper else None,
                       A_equals_B=values['A'] == values['B'], abs_A_minus_B=abs(values['A'] - values['B']),
                       registered_tolerance=float(tol) if tol else None,
                       inside_registered_tolerance=(abs(values['A'] - paper) <= float(tol) + 1e-12 and
                                                    abs(values['B'] - paper) <= float(tol) + 1e-12) if tol else None)
            rows.append(row)
            csv_rows.append(row)
        conditions.append(dict(condition_id=cid, condition=label, metrics=rows))
    record['paper_conditions'] = conditions
    record['not_evaluable'] = dict(conditions=['spatex-1d27f9568767bd95', 'spatex-b8b4f563b8ed2b92', 'spatex-cf26221084c3e53e',
                                               'spatex-3bac5049447a6a79'],
                                   reason='fixed-array-trained model (paper 97.pt) is not released; only the variable-array '
                                          'epoch-85 checkpoint is distributed (checkpoints/manifest.json).')
    # Per-subset summary (all seven released sets, both installations)
    record['per_subset'] = {s: {name: dict(**{m: inst[name]['tables'][s][m] for m in SIGNAL},
                                           **inst[name]['doa']['%s +0' % s]['values'],
                                           doa_valid_scenes=inst[name]['doa']['%s +0' % s]['valid_scenes'])
                                for name in INSTALLATIONS} for s in SUBSETS}
    # Per-scene comparison against the authors' archived exports of the same checkpoint
    comparison = {}
    for s in ('1_4ch_fixed', '3_var_match', '4_var_unmatch'):
        authors, digest = author_scenes(s)
        comparison[s] = dict(author_csv='%s:results/per_scene/pact_full/%s.csv' % (AUTHOR_COMMIT, s), author_csv_sha256=digest,
                             **{name: compare_scenes(inst[name]['scenes'][s][0], authors) for name in INSTALLATIONS})
    record['per_scene_vs_authors'] = comparison
    blob = subprocess.check_output(['git', '-C', str(tree), 'show', '%s:results/figure2_signed.csv' % AUTHOR_COMMIT])
    signed = {}
    for r in csv.DictReader(io.StringIO(blob.decode())):
        if r['model'] == 'PACT (variable-array training)':
            o = int(float(r['offset_deg']))
            if '1_4ch_fixed %+d' % o not in inst['A']['doa']:
                continue
            signed['%+d' % o] = dict(authors=dict(SI_SNRi_dB=float(r['si_snri_db']),
                                                  DOA_drift_deg=float(r['output_label_doa_drift_deg']),
                                                  n_valid_doa=int(r['n_valid_doa'])),
                                     **{n: dict(inst[n]['doa']['1_4ch_fixed %+d' % o]['values'],
                                                valid_scenes=inst[n]['doa']['1_4ch_fixed %+d' % o]['valid_scenes'])
                                        for n in INSTALLATIONS})
    record['figure2_signed_vs_authors'] = dict(source='%s:results/figure2_signed.csv' % AUTHOR_COMMIT,
                                               csv_sha256=hashlib.sha256(blob).hexdigest(), per_signed_offset=signed)
    archived = {}
    for name in ('table1.csv', 'table3_pact.csv'):
        b = subprocess.check_output(['git', '-C', str(tree), 'show', '%s:results/%s' % (AUTHOR_COMMIT, name)]).decode()
        archived[name] = [r for r in csv.DictReader(io.StringIO(b)) if r['model'] == 'pact_full']
    record['authors_archived_tables'] = archived
    RECORD.write_text(json.dumps(record, indent=1, sort_keys=True) + '\n')
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with open(TABLE, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    for c in conditions:
        for r in c['metrics']:
            print('%-26s %-46s paper %9.4f  A %9.4f  B %9.4f  diff %+8.4f  A=B %s  tol %s inside %s' % (
                c['condition'], r['metric'][-46:], r['paper'], r['A'], r['B'], r['diff_A'], r['A_equals_B'],
                r['registered_tolerance'], r['inside_registered_tolerance']))
    for s, comp in comparison.items():
        a = comp['A']['reference_scale_invariant_signal_noise_ratio_i']
        print('per-scene %s vs authors: SI-SNRi mean|d| %.4f p95 %.4f max %.4f; mics equal %d' % (
            s, a['mean_abs'], a['p95_abs'], a['max_abs'], comp['A']['n_valid_mics_equal']))
    print('wrote', RECORD, TABLE)


if __name__ == '__main__':
    main()
