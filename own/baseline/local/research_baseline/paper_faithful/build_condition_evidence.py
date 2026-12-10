"""Build the §15 supplement from the fixed scope, master, protocol and named local receipts.

Run with python3 -B research_baseline/paper_faithful/build_condition_evidence.py
or add --check for read-only byte-for-byte verification. No model or runner is invoked.
The row key is (condition_id, metric). Strict fields come only from the frozen master.
Component columns give the primary published comparison in the later tables (RAW for
PhaseCoder, five outputs for LS-EEND). Reduced retrains carry their own weights and
never count as execution of the authors' checkpoint. Empty score/difference fields
denote missing measurements. Command receipts can refer to historical or proxy runs.
Local coverage describes recorded results and CPU-prepared routes, not a fresh run.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import shlex
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
PF = HERE.relative_to(BASE)
SCOPE = PF / 'CONDITION_SCOPE_20261202.csv'
OUT = HERE / 'CONDITION_EVIDENCE_20261203.csv'
DIRECT = Path('audit/dicow-direct-20261203')
DIRECT_AUDIT = Path('audit/dicow-direct-reaudit-20261203/runs/651c6876a2f045e99dd02c224ff6dbbd')
INPUTS = Path('evidence/inputs')


@cache
def read_json(path):
    return json.loads((BASE / path).read_bytes())


def csv_rows(path):
    with (BASE / path).open(encoding='utf-8', newline='') as stream:
        yield from enumerate(csv.DictReader(stream), 2)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    return None if value in ('', None) or str(value).startswith('n/a') else Decimal(str(value))


def difference(value, paper):
    val = number(value)
    return '' if val is None else format(abs(val - Decimal(str(paper))), 'f')


def one(rows, **match):
    found = [r for r in rows if all(r[k] == v for k, v in match.items())]
    require(len(found) == 1, f'Expected exactly one row for {match}, found {len(found)}')
    return found[0]


def components(scope):
    """Explicit crosswalks for source tables without condition IDs; check paper values at join."""
    result = {}
    tolerance_path = INPUTS / 'spatex-paperfaithful-tolerance-20261202.json'
    tolerance = {(c['condition_id'], c['metric']): c for c in read_json(tolerance_path)['cells_variable_array']}

    def add(cid, metric, row, line, file, *, label, command, weights='', retrain=False):
        key = (cid, metric)
        require(cid in scope and key not in result, f'Unscoped or ambiguous component {key}')
        result[key] = dict(component=label, component_track=row['track'], component_status=row['status'],
                           component_paper=row['paper_value'], component_A=row['ours_A'], component_B=row['ours_B'],
                           component_abs_difference_A=difference(row['ours_A'], row['paper_value']),
                           component_abs_difference_B=difference(row['ours_B'], row['paper_value']),
                           component_checkpoint_sha256=weights, component_command=command,
                           component_csv_record=f'{PF / file}:{line}', component_evidence=row['source_record'],
                           component_uses_retrained_weights=int(retrain))

    for family in ('nemotron', 'lseend', 'phasecoder', 'phasecoder_1p5m', 'spatex_official', 'spatex_fixed4'):
        file = f'{family}_20261202.csv'
        for line, row in csv_rows(PF / file):
            metric = row['metric']
            if family == 'spatex_official':
                cid = row['condition_id']
                tol = tolerance[cid, metric]
                require(all(number(row[k]) == number(tol[k]) for k in ('A', 'B', 'paper')), f'SPATEX tolerance source drift: {cid}/{metric}')
                row.update(track='released evaluation scenes / variable array',
                           status=f"A {tol['pf_word_A']}, B {tol['pf_word_B']}; PF tolerance {tol['pf_tolerance']} (post hoc)",
                           paper_value=row['paper'], ours_A=row['A'], ours_B=row['B'],
                           source_record=f'evidence/inputs/spatex-official-20261202.json; {tolerance_path}')
                add(cid, metric, row, line, file, label='released variable-array 85.pt',
                    command='bash recipes/spatex_official_20261202_labels.sh && bash recipes/spatex_official_20261202_gpu.sh && python3 recipes/spatex_official_20261202_collect.py')
            elif family == 'spatex_fixed4':
                record = read_json(row['source_record'])
                add(row['condition_id'], metric, row, line, file, label=row['component'], retrain=True,
                    weights=record['training']['selection']['checkpoint_sha256'],
                    command='bash recipes/spatex_fixed4_eval_20261202.sh')
            elif family.startswith('phasecoder'):
                small = family == 'phasecoder_1p5m'
                primary = row['condition'].startswith('RAW') if small else row['track'] == 'PAPER_FAITHFUL_RAW'
                if not primary:
                    continue
                dataset = f"RSL2019 {row['split'].split()[0]}" if row['dataset'] == 'RSL2019' else 'LOCATA dev+eval'
                rows = [s for s in scope.values() if s['model'] == 'phasecoder' and
                        ('1.5M' in s['condition']) == small and
                        (('task 3' in s['condition']) == row['split'].startswith('Task 3'))]
                cid = one(rows, dataset=dataset)['condition_id']
                metric = {'MAE deg': 'MAE_deg', 'Acc@10 %': 'Acc10_percent'}[metric]
                mode = 'infer-locata' if dataset == 'LOCATA dev+eval' else 'infer-rsl'
                cmd = 'bash recipes/phasecoder_1p5m_eval_20261202.sh' if small else ' && '.join(
                    f'CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu .artifacts/env/{env}/bin/python -I -B '
                    f'recipes/phasecoder_paperfaithful_20261202.py {mode} --label {side}'
                    for side, env in [('A', 'phasecoder'), ('B', 'phasecoder-independent')])
                if not small:
                    cmd += ' && .artifacts/env/phasecoder/bin/python -I -B recipes/phasecoder_paperfaithful_20261202.py score'
                weights = read_json(row['source_record'])['training']['params_file']['sha256'] if small else ''
                add(cid, metric, row, line, file, label=row['component'] + ' / RAW', command=cmd, weights=weights, retrain=small)
            elif family == 'lseend':
                if row['track'] != 'PAPER_FAITHFUL' or not row['component'].endswith('max_speakers 5'):
                    continue
                dataset = 'AMI dev' if row['split'] == 'dev' else ('AMI test' if 'oracle' in metric else 'AMI eval')
                cid = one([s for s in scope.values() if ('oracle SAD' in s['condition']) == ('oracle' in metric)],
                          model='lseend', dataset=dataset)['condition_id']
                add(cid, 'DER_percent', row, line, file, label=row['component'],
                    command='bash recipes/lseend_paperfaithful_20261202.sh')
            elif row['paper_condition'].startswith('latency ') and ';' not in row['paper_condition'] and row['ours_A']:
                cid = one(scope.values(), model='nemotron', dataset=row['dataset'],
                          condition=row['paper_condition'].removeprefix('latency '))['condition_id']
                add(cid, metric, row, line, file, label=row['component'],
                    command='bash recipes/nemotron_paperfaithful_20261202_gpu.sh && python3 tools/nemotron_paperfaithful_summary_20261202.py')
    return result


def prepared_dicow(scope):
    checks = read_json(DIRECT / 'validation.json')
    rosters = read_json(DIRECT / 'dataset-rosters.json')
    result = {}
    for cid, s in scope.items():
        if s['model'] != 'dicow' or s['master_status'] not in ('PARTIAL', 'NOT_STARTED'):
            continue
        split = {'NOTSOFAR-1 Small-SDM': 'nsf', 'Libri3Mix both': 'libri3-both'}[s['dataset']]
        mode = 'oracle' if s['condition'].startswith('oracle') else 'diar'
        commands = []
        receipt = checks['inputs'][split]
        for side in ('a', 'b'):
            cfg = checks['installations'][side]
            require(cfg['configs'][f'{split}/{mode}'] and
                    rosters[side][split]['ordered_cut_session_sha256'] == receipt['ordered_cut_session_sha256'] and
                    rosters[side][split]['cuts'] == receipt['cuts'], f'Preflight roster mismatch for {cid}/{side}')
            if mode == 'diar' and side == 'a':
                require(cfg['driver_samples'][split]['mask_items'] > 0, f'Missing primary driver sample for {cid}')
            for step in (['segments', 'diar'] if mode == 'diar' else ['oracle']):
                commands.append(f'python3 -B {DIRECT}/direct.py {step} {split} --installation {side}')
        result[cid] = ' && '.join(commands)
    return result


@cache
def model_locks(model):
    """Model-level version inventory. Recorded launch settings separately identify bound runtimes."""
    packages = ('torch==', 'jax==', 'nemo-toolkit==', 'pyannote.audio==', 'diarizen==', 'transformers==')
    locks = {}
    for path in sorted((BASE / 'locks/environments').glob(model + '*.txt')):
        data = path.read_bytes()
        locks[str(path.relative_to(BASE))] = dict(sha256=hashlib.sha256(data).hexdigest(),
            versions=[s for s in data.decode().splitlines() if s.startswith(packages) or
                      (s.startswith('#') and 'python 3.' in s.lower())])
    return compact(locks)


def rerun(s, p, direct):
    """Helper/recipe commands for the frozen result; raw recorded argv is a separate column."""
    model, dataset, status = s['model'], s['dataset'], s['master_status']
    if s['condition_id'] in direct:
        return direct[s['condition_id']], f'{DIRECT}/README.md (prepared whole-condition route)'
    if status in ('BLOCKED_ACCESS', 'BLOCKED_ASSET'):
        return '', ''
    if model == 'dixtral':
        if dataset == 'NSF-QA eval':
            return 'python3 tools/run_dixtral_primary.py', 'tools/run_dixtral_primary.py (summary shards and scorer)'
        split = {'AMI SDM': 'ami-sdm', 'NOTSOFAR-1 Small-SDM': 'nsf'}.get(dataset)
        if split is None:
            split = 'lsmix-' + dataset.split()[1]
        return f'python3 -u tools/run_dixtral_asr.py --pinned-runtime {split}', 'tools/reproduce.py (installation A)'
    if model == 'dicow':
        run = Path(p['run_evidence'][0]).parent.name.removeprefix('dicow-official-tree-condition-a-')
        require(run.startswith('dicow-'), f'Unrecognized DiCoW run for {s["condition_id"]}')
        return f'python3 -u tools/dicow_official_full.py {run} --installation a', 'tools/dicow_official_full.py (requires completed roster and any driver)'
    if model == 'lseend' and 'oracle SAD' in s['condition']:
        raw = p['run_evidence'][0].removesuffix('-oracle-sad')
        expected = 18 if dataset == 'AMI dev' else 16
        return (f'.artifacts/env/lseend/bin/python -B recipes/lseend_oracle_sad.py {raw} '
                f'"$NEW_OUTPUT_DIR" --expected {expected}', 'recipes/lseend_oracle_sad.py (postprocess A; supply a fresh output directory)')
    return f'python3 tools/reproduce.py {model}', 'tools/reproduce.py (model-wide recipe)'


def remaining(s, blocker, extra, prepared):
    status = s['master_status']
    if status == 'PASS':
        return 'None for the frozen PASS.', 'master_evaluation.csv'
    if prepared:
        return 'Run the full official A/B route and score every session.', f'{DIRECT}/README.md'
    if s['model'] == 'spatex':
        if s['later_asset_evidence']:
            return ('Review the released-scene A/B comparison under the registered Strict protocol and tolerances.',
                    extra['component_evidence'])
        return "Obtain the authors' fixed-array 97.pt and evaluate on the released scenes.", 'evidence/inputs/spatex-official-20261202.json'
    if blocker:
        return f'{blocker["user_action"]} — {blocker["exact_files"]}', blocker['evidence']
    if s['access_gate'] != 'no paid or user-approval exclusion':
        return s['registered_access_reason'], 'evidence/free-scope-20261128.csv'
    if status == 'MISMATCH':
        return 'Resolve the recorded discrepancy and repeat the affected evaluation.', 'master_evaluation.csv (root_cause / metric_notes)'
    return 'Verify the documented protocol and independent full-condition measurements.', 'official_protocol_manifest.json (protocol_notes)'


def audited_decodes(ids):
    run = BASE / DIRECT_AUDIT
    snapshots = sorted(run.glob('report-*.json'))
    if not snapshots:
        return {}
    path = run / 'final.json' if (run / 'final.json').exists() else snapshots[-1]
    report = json.loads(path.read_bytes())
    require(report['invocation'] == run.name and set(report['conditions']) == set(ids), 'DiCoW audit scope changed')
    result = {}
    for cid, condition in report['conditions'].items():
        item = {}
        for side, record in condition['sides'].items():
            if record['status'] != 'verified':
                continue
            source = run / record['evidence']
            raw = source.read_bytes()
            require(source.resolve().parent == run.resolve() and hashlib.sha256(raw).hexdigest() == record['evidence_sha256'],
                    'DiCoW verified score digest changed')
            score = json.loads(raw)
            require((score['split'], score['stage'], score['side']) == (condition['split'], condition['mode'], side)
                    and score['tcpWER_percent'] == record['tcpWER_percent'], 'DiCoW independent score identity changed')
            tag = side.upper()
            item.update({f'followup_{tag}': score['tcpWER_percent'],
                         f'followup_abs_difference_{tag}': score['absolute_difference_pp'],
                         f'followup_within_tolerance_{tag}': score['within_tolerance'],
                         f'followup_evidence_{tag}': str(source.relative_to(BASE)),
                         f'followup_evidence_sha256_{tag}': record['evidence_sha256']})
        if item:
            item.update(followup_status=condition['status'], followup_paper=condition['published_percent'],
                        followup_tolerance=condition['tolerance_pp'])
            result[cid] = item
    return result


def build():
    require(hashlib.sha256((BASE / SCOPE).read_bytes()).hexdigest() ==
            '53eb691b256de33dfc9bdd6a17c21031363c914c0cfa0a0832d4fa61ccf83003', 'Fixed scope bytes changed')
    scope = {s['condition_id']: dict(s, scope_line=i) for i, s in csv_rows(SCOPE)}
    protocol = read_json('official_protocol_manifest.json')
    extra = components(scope)
    direct = prepared_dicow(scope)
    audited = audited_decodes(direct)
    blockers = {s['condition_id']: s for _, s in csv_rows('evidence/blocked-reaudit-20261128.csv')}
    groups = defaultdict(list)
    for line, row in csv_rows('master_evaluation.csv'):
        if row['condition_id'] in scope:
            groups[row['condition_id']].append((line, row))

    result, coverage = [], Counter()
    for cid, s in scope.items():
        p = protocol['conditions'][cid]
        model, status = s['model'], s['master_status']
        rows = groups[cid]
        snapshot = json.loads(s['master_metrics'], parse_float=Decimal)
        require(set(snapshot) == set(p['metrics']) == {r['metric'] for _, r in rows}
                and len(rows) == len(snapshot) == int(s['metric_rows'])
                and [i for i, _ in rows] == list(map(int, s['master_lines'].split(','))), f'Metric roster drift: {cid}')
        require(all(s[k] == p[k] for k in ('model', 'dataset', 'split', 'condition', 'checkpoint_key')) and
                p['status'] == status, f'Protocol identity drift: {cid}')
        settings = p['protocol_settings'].get('observed_launch_settings', {})
        argv = {path: shlex.join(settings[path]['settings']) for path in p['command_files']
                if isinstance(settings[path]['settings'], list)}
        versions = {path: {k: v for k, v in rec['settings'].items() if k.endswith('_version') or k == 'python'}
                    for path, rec in settings.items() if isinstance(rec['settings'], dict)}
        rerun_cmd, cmd_source = rerun(s, p, direct)
        records = []
        for line, r in rows:
            metric = r['metric']
            require(all(s[k] == r[k] for k in ('model', 'dataset', 'split', 'checkpoint_key')) and
                    r['evaluation_condition'] == s['condition'] and r['status'] == status, f'Master identity drift: {cid}')
            for k, col in [('paper', 'published_score'), ('A', 'environment_a_score'), ('B', 'environment_b_score'),
                           ('tolerance', 'allowed_tolerance')]:
                require(number(snapshot[metric][k]) == number(r[col]), f'Frozen {col} drift: {cid}/{metric}')
            cell = p['metrics'][metric]
            require([cell[k] for k in ('table', 'row', 'column')] == [r[k] for k in ('paper_table', 'paper_row', 'paper_column')]
                    and number(cell['published']) == number(r['published_score']), f'Published cell drift: {cid}/{metric}')
            comp = extra.pop((cid, metric), {})
            if comp:
                require(number(comp['component_paper']) == number(r['published_score']), f'Component paper drift: {cid}/{metric}')
                if not comp['component_uses_retrained_weights']:
                    comp['component_checkpoint_sha256'] = r['checkpoint_sha256']
            action, basis = remaining(s, blockers.get(cid), comp, cid in direct)
            rec = dict(condition_id=cid, model=model, paper_component=r['paper_row'], dataset=s['dataset'],
                       split=s['split'], condition=s['condition'], metric=metric, strict_status=status,
                       in_approved_model_scope=s['in_approved_model_scope'], ever_pass=s['ever_pass_in_master_history'],
                       protocol_registration=s['protocol_verification'],
                       tier=s['tier'], access_gate=s['access_gate'], registered_asset_class=s['registered_asset_class'],
                       paper_table=r['paper_table'], paper_column=r['paper_column'], paper=r['published_score'],
                       strict_A=r['environment_a_score'], strict_B=r['environment_b_score'],
                       absolute_difference_A=difference(r['environment_a_score'], r['published_score']),
                       absolute_difference_B=difference(r['environment_b_score'], r['published_score']),
                       allowed_tolerance=r['allowed_tolerance'], within_tolerance_A=r['within_tolerance_a'],
                       within_tolerance_B=r['within_tolerance_b'], dataset_verified=r['dataset_verified'],
                       protocol_verified=r['protocol_verified'], independent_inference_verified=r['independent_inference_verified'],
                       repository=r['official_repository'], source_commit=r['commit'], checkpoint_key=r['checkpoint_key'],
                       checkpoint_revision=r['checkpoint_revision'], checkpoint_sha256=r['checkpoint_sha256'],
                       recorded_versions=compact({k: v for k, v in versions.items() if v}),
                       model_environment_locks=model_locks(model),
                       protocol_record=f'official_protocol_manifest.json#/conditions/{cid}',
                       master_record=f'master_evaluation.csv:{line}', scope_record=f'{SCOPE}:{s["scope_line"]}',
                       frozen_source_revision=s['source_revision'],
                       evidence_path=r['evidence_path'], dataset_evidence=compact(p['dataset_evidence']),
                       dataset_hash_record=f'official_protocol_manifest.json#/conditions/{cid}/dataset_evidence_sha256',
                       command_records=compact(p['command_files']), recorded_commands=compact(argv),
                       rerun_command=rerun_cmd, rerun_command_source=cmd_source, metric_notes=r['metric_notes'],
                       root_cause=r['root_cause'], remaining_action=action, action_source=basis,
                       partial_decode=s['dicow_partial_evidence'], historical_scored_sessions=s['scored_sessions'],
                       historical_cutset_sessions=s['cutset_sessions'], scope_evidence=s['evidence'], **comp)
            if cid in audited:
                latest = audited[cid]
                require(len(rows) == 1 and number(rec['paper']) == number(latest['followup_paper'])
                        and number(rec['allowed_tolerance']) == number(latest['followup_tolerance']),
                        'DiCoW audit paper target or tolerance differs from registration')
                rec.update(latest)
                if latest['followup_status'] == 'both_verified':
                    meets = all(latest[f'followup_within_tolerance_{side}'] for side in ('A','B'))
                    rec['remaining_action'] = ('Verify direct-run provenance under the frozen Strict issuer policy.'
                                               if meets else 'Investigate the verified full-split tcpWER discrepancy.')
                    rec['action_source'] = str(DIRECT_AUDIT)
                    if cid in {'dicow-4e412db5c1554a88', 'dicow-c89526e8f05b76e2'} and meets:
                        rec['remaining_action'] = 'Full A/B evaluation complete. Preserve separately under the existing Strict policy (user decision, 2026-12-03).'
                        rec['action_source'] = 'FINAL_DIRECTIVE_STATE.md#dicow-direct-decision'
                else:
                    rec['remaining_action'] = 'Finish and independently score the other installation.'
            records.append(rec)
        def complete(track):
            return any(all(number(r.get(f'{track}_{side}')) is not None and
                           (track == 'strict' or r.get('component_uses_retrained_weights') == 0)
                           for r in records) for side in ('A', 'B'))
        if complete('strict'):
            state, proof = 'measured: frozen master', 'master_record'
        elif complete('component'):
            state, proof = 'measured: released checkpoint / later evaluation protocol', 'component_csv_record'
        elif cid in audited:
            state, proof = 'measured: independent direct full-split score', 'followup_evidence_A or followup_evidence_B'
        elif cid in direct:
            state = 'prepared: full input validated, whole-condition ASR score pending'
            proof = f'{DIRECT}/validation.json; {DIRECT}/dataset-rosters.json; {DIRECT_AUDIT}'
        elif s['counts_after_paid_approval_and_unreleased_checkpoint_exclusions'] == '0':
            state, proof = 'blocked: access or missing official weights', 'scope_record; action_source'
        else:
            state, proof = 'unknown', ''
        coverage[state] += 1
        for rec in records:
            rec.update(local_execution_evidence=state, local_execution_basis=proof)
        result.extend(records)
    require(not extra, f'Unmatched component records: {list(extra)}')
    passed = [s for s in scope.values() if s['master_status'] == 'PASS']
    counts = (len(scope), len(result), len(passed), sum(s['in_approved_model_scope'] == '1' for s in passed),
              sum(s['ever_pass_in_master_history'] == '1' for s in scope.values()), sum(r['strict_status'] == 'PASS' for r in result))
    require(counts == (126, 283, 35, 27, 55, 35), f'Scope or PASS counts changed: {counts}')
    require(Counter(s['model'] for s in passed) == {'community': 6, 'diarizen': 10, 'dixtral': 3, 'dicow': 16},
            'Frozen per-model PASS counts changed')
    stream = io.StringIO(newline='')
    fields = dict.fromkeys(k for row in result for k in row)
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(result)
    return stream.getvalue().encode(), coverage


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify existing output without writing')
    args = parser.parse_args()
    content, coverage = build()
    if args.check:
        require(OUT.read_bytes() == content, 'Derived CSV differs from the current join')
    else:
        with tempfile.NamedTemporaryFile(dir=HERE, delete=False) as tmp:
            try:
                tmp.write(content)
                tmp.flush()
                os.fsync(tmp.fileno())
                os.chmod(tmp.name, OUT.stat().st_mode & 0o777 if OUT.exists() else 0o644)
                os.replace(tmp.name, OUT)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    print('126 conditions, 283 metric rows. Strict PASS 35 (27 approved, 8 outside). Ever PASS 55.')
    scope_rows = list(csv.DictReader((BASE / SCOPE).open()))
    approved = [r for r in scope_rows if r['in_approved_model_scope'] == '1']
    for label, pool in [('all targeted', scope_rows), ('approved', approved)]:
        passes = [r for r in pool if r['master_status'] == 'PASS']
        disclosed = sum(r['protocol_verification'] == 'verified_post_hoc_disclosed' for r in passes)
        print(f'{label}: {len(passes)}/{len(pool)} PASS; {disclosed} explicitly post-hoc; '
              f'{len(passes)-disclosed}/{len(pool)} after excluding those PASSes from the numerator.')
    print('Unique conditions by local execution evidence:', dict(coverage))
    measured = sum(n for label, n in coverage.items() if label.startswith('measured:'))
    prepared = sum(n for label, n in coverage.items() if label.startswith('prepared:'))
    print(f'Documented local evaluation paths: {measured + prepared} ({measured} measured, {prepared} prepared without a verified full-split score).')
