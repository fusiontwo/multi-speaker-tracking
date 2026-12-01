"""SPATEX Strict attempt 2026-12-01: collect the A/B results of the registered evaluation into one record,
evidence/inputs/spatex-strict-20261201.json (inputs and hashes, commands, identity checks, per-condition per-metric A/B
values, published values, registered tolerances, inside/outside). Read-only on everything else; changes no verdict code.
Usage: python3 recipes/spatex_strict_20261201_collect.py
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
O = R / 'outputs/spatex-strict-20261201'
RECORD = base / 'evidence/inputs/spatex-strict-20261201.json'
CHECKPOINT = tree / 'checkpoints/spatex_variable.pt'
CHECKPOINT_SHA256 = '99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815'
AUTHOR_COMMIT = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'
OFFSETS = (0, -5, 5, -10, 10, -15, 15)
INSTALLATIONS = {'A': R / 'env/spatex-gpu/bin/python', 'B': R / 'env/spatex-gpu-b/bin/python'}


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def table(path, testset):
    """Row 'spatex_variable' of the official evaluator's subset table, after checking its header."""
    lines = Path(path).read_text().splitlines()
    assert lines[1] == '# Testset: %s' % testset and lines[2] == '# Samples: 500', lines[:3]
    rows = [l.split() for l in lines if l and not l.startswith('#')]
    header, values = rows[0], [r for r in rows[1:] if r[0] == 'spatex_variable']
    assert len(values) == 1 and header[0] == 'model'
    return {k: float(v) for k, v in zip(header[1:], values[0][1:])}


def doa_run(E, subset, offset, python):
    dest = E / ('doa-%s' % subset) / ('offset-%+d' % offset)
    result = dest / 'spatex_variable' / subset
    manifest = read(result / 'manifest.json')
    testset = O / 'Testset/seg_2s' / subset
    assert manifest['num_samples'] == 500 and manifest['offsets_deg'] == [float(offset)]
    assert manifest['estimator'] == 'srp_phat' and manifest['signal_metric_scope'] == 'reference_channel_0'
    assert manifest['use_amp'] is False and Path(manifest['testset']) == testset
    assert Path(manifest['checkpoint']) == CHECKPOINT and manifest['checkpoint_epoch'] == 85
    assert Path(manifest['label_cache']) == E / ('doa-%s' % subset) / 'labels.csv'
    with open(result / 'per_sample.csv') as stream:
        items = list(csv.DictReader(stream))
    with open(result / 'summary.csv') as stream:
        summary, = list(csv.DictReader(stream))
    assert sorted(r['sample_id'] for r in items) == ['%06d' % i for i in range(500)]
    assert all(float(r['doa_offset_deg']) == offset and r['subset'] == subset for r in items)
    assert all(Path(r['checkpoint']) == CHECKPOINT for r in items)
    log = Path(str(dest) + '.log').read_text()
    command = Path(str(dest) + '.command').read_text().split()
    assert command == ['cwd=%s' % tree, 'python=%s' % python, 'subset=%s' % subset, 'offset=%d' % offset], command
    assert 'Traceback' not in log
    valid = [float(r['doa_drift_deg']) for r in items
             if r['label_valid_estimation'] == 'True' and r['output_valid_estimation'] == 'True']
    values = dict(SI_SNRi_dB=statistics.mean(float(r['reference_scale_invariant_signal_noise_ratio_i']) for r in items),
                  DOA_drift_deg=statistics.mean(valid), Pres_at_5_percent=100 * sum(d <= 5. for d in valid) / len(valid))
    assert int(summary['n_samples']) == 500 and int(summary['n_valid']) == len(valid)
    assert math.isclose(values['SI_SNRi_dB'], float(summary['reference_scale_invariant_signal_noise_ratio_i']), abs_tol=1e-8)
    assert math.isclose(values['DOA_drift_deg'], float(summary['mean_doa_drift_deg']), abs_tol=1e-8)
    assert math.isclose(values['Pres_at_5_percent'] / 100, float(summary['pres_at_5deg']), abs_tol=1e-12)
    return dict(values=values, valid_scenes=len(valid), per_sample_sha256=sha(result / 'per_sample.csv'),
                summary_sha256=sha(result / 'summary.csv'), manifest_sha256=sha(result / 'manifest.json'))


def installation(name):
    E = O / ('eval-' + name)
    python = INSTALLATIONS[name]
    out = dict(python=str(python), cuda_check=(E / 'cuda-check.txt').read_text().strip())
    log = (E / 'run_testsets.log').read_text()
    tables = {}
    for subset in ('1_4ch_fixed', '3_var_match'):
        path = E / 'run_testsets' / (subset + '.txt')
        assert ('Updated %s [spatex_variable]' % path) in log, 'subset %s not completed' % subset
        tables[subset] = dict(values=table(path, O / 'Testset/seg_2s' / subset), sha256=sha(path))
    out['run_testsets'] = dict(log_sha256=sha(E / 'run_testsets.log'), tables=tables,
                               log_has_traceback='Traceback' in log)
    mismatch_log = (E / 'doa-mismatch.log').read_text()
    out['eval_doa_mismatch'] = dict(log=str(E / 'doa-mismatch.log'), log_tail=mismatch_log.strip().splitlines()[-4:],
                                    output_written=(E / 'doa-mismatch/spatex_variable/summary.csv').is_file())
    labels = {}
    for subset in ('1_4ch_fixed', '3_var_match'):
        cache = E / ('doa-%s' % subset) / 'labels.csv'
        labels[subset] = dict(labels_csv_sha256=sha(cache), labels_json=read(cache.with_suffix('.json')))
    out['label_caches'] = labels
    runs = {'1_4ch_fixed %+d' % o: doa_run(E, '1_4ch_fixed', o, python) for o in OFFSETS}
    runs['3_var_match +0'] = doa_run(E, '3_var_match', 0, python)
    out['eval_doa_preservation'] = runs
    # Every one of the 8 runs has exactly one successful execution (A: 3 in the first group, 5 re-run after CUDA OOM).
    exits = (E / 'doa-exit-codes.txt').read_text().splitlines()
    resume = E / 'doa-exit-codes-resume.txt'
    if resume.exists():
        exits += resume.read_text().splitlines()
    ok = sorted(l[:-len(' exit 0')] for l in exits if l.endswith(' exit 0'))
    expected = sorted(['3_var_match 0'] + ['1_4ch_fixed %d' % o for o in OFFSETS])
    assert ok == expected, (ok, expected)
    out['doa_exit_codes'] = exits
    failed = E / 'failed-oom-attempt1'
    if failed.exists():
        out['failed_first_attempt'] = dict(
            folder=str(failed), cause='CUDA out of memory at start-up: 4 parallel eval_doa_preservation processes x ~4.4 GB > 15.5 GB',
            logs={str(p.relative_to(failed)): ('OutOfMemoryError' in p.read_text()) for p in sorted(failed.rglob('*.log'))},
            outputs_written=sorted(str(p.relative_to(failed)) for p in failed.rglob('*.csv')))
    return out


def master_rows():
    rows = [r for r in csv.DictReader(open(base / 'master_evaluation.csv')) if r['model'] == 'spatex']
    return {(r['condition_id'], r['metric']): r for r in rows}


def author_means():
    means = {}
    for subset in ('1_4ch_fixed', '3_var_match'):
        blob = subprocess.check_output(['git', '-C', str(tree), 'show',
                                        '%s:results/per_scene/pact_full/%s.csv' % (AUTHOR_COMMIT, subset)])
        rows = list(csv.DictReader(io.StringIO(blob.decode())))
        assert len(rows) == 500
        cols = [c for c in rows[0] if c not in ('sample_id', 'scene_id', 'sample_key', 'n_valid_mics')]
        means[subset] = dict(csv_sha256=hashlib.sha256(blob).hexdigest(), columns=cols,
                             means={c: statistics.mean(float(r[c]) for r in rows) for c in cols})
    return means


# Condition -> (metric, source) ; source = (kind, subset, key or offsets)
CONDITIONS = [
    ('spatex-17bb419231e73579', '4ch fixed', [
        ('reference_scale_invariant_signal_noise_ratio_i', ('table', '1_4ch_fixed', 'reference_scale_invariant_signal_noise_ratio_i')),
        ('delta_IPD_mean', ('table', '1_4ch_fixed', 'delta_IPD_mean')),
        ('delta_ITD_gccphat_mean', ('table', '1_4ch_fixed', 'delta_ITD_gccphat_mean')),
        ('Figure2_reference_SI_SNRi_dB', ('doa', '1_4ch_fixed', 'SI_SNRi_dB', (0,))),
        ('DOA_drift_deg', ('doa', '1_4ch_fixed', 'DOA_drift_deg', (0,)))]),
    ('spatex-6d9b1c1a7c521169', '2-8 matched', [
        ('reference_scale_invariant_signal_noise_ratio_i', ('table', '3_var_match', 'reference_scale_invariant_signal_noise_ratio_i')),
        ('reference_signal_noise_ratio_i', ('table', '3_var_match', 'reference_signal_noise_ratio_i')),
        ('pesq_nb', ('table', '3_var_match', 'pesq_nb')),
        ('stoi', ('table', '3_var_match', 'stoi')),
        ('delta_IPD_mean', ('table', '3_var_match', 'delta_IPD_mean')),
        ('delta_ITD_gccphat_mean', ('table', '3_var_match', 'delta_ITD_gccphat_mean')),
        ('delta_ILD_mean', ('table', '3_var_match', 'delta_ILD_mean')),
        ('DOA_drift_deg', ('doa', '3_var_match', 'DOA_drift_deg', (0,))),
        ('Pres_at_5_percent', ('doa', '3_var_match', 'Pres_at_5_percent', (0,)))]),
] + [
    (cid, '4ch fixed, absolute DOA cue error %d deg' % m, [
        ('reference_scale_invariant_signal_noise_ratio_i', ('doa', '1_4ch_fixed', 'SI_SNRi_dB', (-m, m))),
        ('DOA_drift_deg', ('doa', '1_4ch_fixed', 'DOA_drift_deg', (-m, m)))])
    for cid, m in (('spatex-18c7b341d8772d86', 5), ('spatex-48b93757a3b2f5aa', 10), ('spatex-1ae8bb6c607b5a19', 15))]

AUTHOR_CSV_COLUMN = {'reference_scale_invariant_signal_noise_ratio_i': 'reference_scale_invariant_signal_noise_ratio_i',
                     'reference_signal_noise_ratio_i': 'reference_signal_noise_ratio_i', 'pesq_nb': 'pesq_nb', 'stoi': 'stoi',
                     'delta_IPD_mean': 'delta_IPD_mean', 'delta_ITD_gccphat_mean': 'delta_ITD_gccphat_mean',
                     'delta_ILD_mean': 'delta_ILD_mean'}
GOLDEN_KEY = {'reference_scale_invariant_signal_noise_ratio_i': 'SI-SNRi', 'reference_signal_noise_ratio_i': 'SNRi',
              'pesq_nb': 'PESQ', 'stoi': 'STOI', 'delta_IPD_mean': 'dIPD', 'delta_ITD_gccphat_mean': 'dITD',
              'delta_ILD_mean': 'dILD'}


def value(inst, source):
    if source[0] == 'table':
        return inst['run_testsets']['tables'][source[1]]['values'][source[2]]
    _, subset, key, offsets = source
    return statistics.mean(inst['eval_doa_preservation']['%s %+d' % (subset, o)]['values'][key] for o in offsets)


def main():
    identity = read(O / 'records/identity-main.json')
    control = read(O / 'records/identity-thread-control.json')
    assert identity['passed_i_to_iii'] is True
    inst = {name: installation(name) for name in INSTALLATIONS}
    master = master_rows()
    authors = author_means()
    golden = read(base / 'evidence/inputs/spatex-golden-comparison.json')['runs']
    recovered_1128 = {'1_4ch_fixed': ('spatex-recovered-seed/table-cuda/1_4ch_fixed/500', 'CUDA, eval batch 2 (no batch-8 CUDA run of 1_4ch_fixed exists)'),
                      '3_var_match': ('spatex-recovered-seed/table-default-batch-cuda/3_var_match/500', 'CUDA, eval batch 8 (release default)')}
    conditions = []
    for cid, label, metrics in CONDITIONS:
        rows = []
        for metric, source in metrics:
            m = master[(cid, metric)]
            published = float(m['published_score'])
            tol = float(m['allowed_tolerance']) if m['allowed_tolerance'] else None
            a, b = value(inst['A'], source), value(inst['B'], source)
            row = dict(metric=metric, source=source[0] if source[0] == 'table' else 'eval_doa_preservation offsets %s' % list(source[3]),
                       published=published, A=a, B=b, signed_difference_A=a - published, signed_difference_B=b - published,
                       registered_tolerance=tol, gated=tol is not None,
                       inside_A=None if tol is None else abs(a - published) <= tol,
                       inside_B=None if tol is None else abs(b - published) <= tol)
            if source[0] == 'table':
                subset = source[1]
                row['authors_per_scene_csv_mean'] = authors[subset]['means'][AUTHOR_CSV_COLUMN[metric]]
                key, note = recovered_1128[subset]
                row['recovered_seed_20261128'] = dict(value=golden[key]['metrics'][GOLDEN_KEY[metric]]['ours_mean'], run=key, note=note)
            if 'cue error' in label and metric == 'reference_scale_invariant_signal_noise_ratio_i':
                row['registered_tool'] = 'eval_doa_mismatch'
                row['registered_tool_ran'] = inst['A']['eval_doa_mismatch']['output_written'] and inst['B']['eval_doa_mismatch']['output_written']
                row['note'] = ('Value from eval_doa_preservation (the official cue-error command of docs/DATA_AND_METRICS.md and the '
                               'route of tools/spatex_figure2.py). The registration names eval_doa_mismatch for this metric; see '
                               'deviations. Not a gate result until the user decides.')
                row['gate_status'] = 'NOT EVALUABLE AS REGISTERED' if not row['registered_tool_ran'] else 'registered tool ran'
            rows.append(row)
        conditions.append(dict(condition_id=cid, condition=label, metrics=rows))
    blob = subprocess.check_output(['git', '-C', str(tree), 'show', '%s:results/figure2_signed.csv' % AUTHOR_COMMIT])
    signed = {}
    for r in csv.DictReader(io.StringIO(blob.decode())):
        if r['model'] == 'PACT (variable-array training)':
            assert r['checkpoint'] == '85.pt' and int(r['n_scenes']) == 500
            o = int(float(r['offset_deg']))
            signed['%+d' % o] = dict(
                authors=dict(SI_SNRi_dB=float(r['si_snri_db']), DOA_drift_deg=float(r['output_label_doa_drift_deg']),
                             n_valid_doa=int(r['n_valid_doa'])),
                **{n: dict(inst[n]['eval_doa_preservation']['1_4ch_fixed %+d' % o]['values'],
                           valid_scenes=inst[n]['eval_doa_preservation']['1_4ch_fixed %+d' % o]['valid_scenes'])
                   for n in INSTALLATIONS})
    figure2 = dict(source='src/spatex@9f9f2b5:results/figure2_signed.csv (comparison only)',
                   csv_sha256=hashlib.sha256(blob).hexdigest(), per_signed_offset=signed)
    deviations = [
        'Cue-error SI-SNRi: the registration names eval_doa_mismatch. Run as registered (A and B), it stops before any '
        'inference with KeyError: scale_invariant_signal_noise_ratio_i in _best_checkpoint (eval_doa_mismatch.py:53): the script '
        'has no checkpoint argument and always selects "best" from payload["val_metrics"], which is empty in the released '
        '85.pt (keys: model_state_dict, epoch, train_metrics, val_metrics={}). docs/DATA_AND_METRICS.md@9d0cd2d5 says the '
        '"best" selector requires validation history from a full training checkpoint and gives eval_doa_preservation with '
        '--offsets -15 -10 -5 0 5 10 15 on 1_4ch_fixed as the cue-error command. The cue-error SI-SNRi values in this record '
        'come from eval_doa_preservation (the runs registered for the cue-error DOA drift, the route of tools/spatex_figure2.py); '
        'they are reported with inside/outside but are NOT a gate result until the user decides.',
        'Thread control (iv): 1 thread against 4 threads (OMP/MKL/PRA_NUM_THREADS=4), not against the default thread count '
        '(os.cpu_count() = 16 for pyroomacoustics on this machine), because this run was limited to 4 CPU threads. A 1-vs-16 '
        'pyroomacoustics control on the same two demo scenes exists from 2026-11-28 (evidence/inputs/spatex-demo-rir-threads-*.json).',
        'run_testsets: --n_workers 0 (README/argparse default 4) and OMP/MKL/OPENBLAS_NUM_THREADS=1, for the 4-thread limit; the '
        'workers only load saved WAVs (no numeric effect). eval_batch_size 8 and AMP float16 are the release defaults (not passed).',
        'eval_doa_preservation: the arguments of tools/spatex_figure2.py (one offset per run, --n_workers 0, --batch_size 2, no '
        'AMP, explicit checkpoint path), called directly (without the waveform-saving wrapper recipes/spatex_figure2.py). Runs '
        'were parallel processes under one lease acquisition: the first A group (4 parallel) lost 5 of 8 runs to CUDA OOM at '
        'start-up (logs in eval-A/failed-oom-attempt1); those 5 were re-run unchanged with 2 parallel; B ran with 2 parallel.',
        'SRP-PHAT label caches were built on CPU (eval_doa_preservation --build_label_cache returns before any CUDA call) after '
        'the identity checks and before the GPU phase, one per installation; A and B caches are byte-identical.',
        'The official evaluator appends to the git-ignored experiments/spatex_variable/run_testsets.log in the official tree '
        '(unavoidable with the README command); no tracked file changed (tree checked before and after).',
        'Not done here because the brief forbids editing research_baseline/*.json: the CE1 spec asks for an entry in '
        'research_baseline/post_hoc_decisions.json.',
        'Installation A is env/spatex-gpu (Python 3.12.3, torch 2.8.0+cu128) as registered, not the release pins (Python 3.8.20, '
        'torch 2.4.1): hardware-forced for the RTX 5080 and disclosed since Track B; installation B uses the same lock.']
    record = dict(
        deviations=deviations,
        figure2_signed_offsets=figure2,
        name='SPATEX Strict attempt on recovered-rule scenes (user decision CE1, POST HOC)',
        protocol='PROTOCOL.md "Registered 2026-12-01 03:01 KST" (commit f89896e5c); spec research_baseline/deep-search-20261201/spatex.json CE1',
        label="recovered-rule scenes, equal to the authors' at most up to PCM16 rounding, seed rule unpublished, post hoc",
        written=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        inputs=dict(official_tree=dict(path=str(tree), commit='9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05'),
                    checkpoint=dict(path=str(CHECKPOINT), sha256=sha(CHECKPOINT)),
                    config_sha256=sha(tree / 'configs/spatex_variable.json'),
                    testset_manifest=dict(path=str(O / 'Testset.sha256'), sha256=sha(O / 'Testset.sha256')),
                    demo_seg6_manifest=dict(path=str(O / 'demo-seg6/Testset.sha256'), sha256=sha(O / 'demo-seg6/Testset.sha256')),
                    recipes={p.name: sha(p) for p in sorted((base / 'recipes').glob('spatex_strict_20261201*'))}),
        scene_build=dict(main=read(O / 'records/build-seg2.json'), demo_seg6=read(O / 'records/build-seg6-demo.json'),
                         thread_control_seg2=read(O / 'records/build-thread-control-4-seg2.json'),
                         thread_control_seg6=read(O / 'records/build-thread-control-4-seg6.json')),
        identity_checks=dict(main=identity, thread_control_iv=control),
        installation_b=dict(build_log_dir=str(O / 'env-b-build'), env_check=read(O / 'env-b-build/env-check.json')),
        evaluation=inst, conditions=conditions)
    assert record['inputs']['checkpoint']['sha256'] == CHECKPOINT_SHA256
    RECORD.write_text(json.dumps(record, indent=2) + '\n')
    for c in conditions:
        for r in c['metrics']:
            print('%-45s %-48s A %.6f B %.6f paper %.6f tol %s in %s/%s' % (c['condition'][:45], r['metric'], r['A'], r['B'], r['published'],
                                                                           r['registered_tolerance'], r['inside_A'], r['inside_B']))


if __name__ == '__main__':
    main()
