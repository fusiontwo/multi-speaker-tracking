"""Rebuild full-split results from saved pair lags; --verify uses only the audit directory."""
import argparse
import csv
import io
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import ART, MICS, SETS, digest
from provenance import AUTHOR, METRIC, author_blob, export


def indexed_csv(stream, subset):
    result = {}
    for row in csv.DictReader(stream):
        uid = row['sample_id']
        assert row['sample_key'] == subset + '/' + uid and row['scene_id'] == uid
        assert int(row['n_valid_mics']) == MICS[subset] and uid not in result
        result[uid] = float(row[METRIC])
    assert set(result) == {'%06d' % i for i in range(500)}
    return result


def integer_bins(us, pairs):
    steps = round(us * pairs / 125)
    assert abs(us - steps * 125 / pairs) < 0.001
    return steps


def raw_rows(subset, live=False):
    provenance = json.loads((HERE / 'provenance.json').read_bytes())
    assert digest((HERE / 'score.py').read_bytes()) == provenance['inference_sha256']
    assert digest((HERE / 'PLAN.md').read_bytes()) == provenance['preregistration_sha256']
    cfg = ('artifact/src/spatex/configs/spatex_variable.json' if subset == SETS[0] else
           'artifact/outputs/spatex-official-20261202/independent-cpu/spatex_variable_model_maxmics10.json')
    result = {}
    for parity in (0, 1):
        path = HERE / 'rows' / ('%s-%d.jsonl' % (subset, parity))
        run_spec = dict(script=provenance['inference_sha256'],
                        checkpoint=provenance['file_sha256']['artifact/src/spatex/checkpoints/spatex_variable.pt'],
                        cfg=provenance['file_sha256'][cfg], torch=provenance['torch'], threads=2,
                        subset=subset, parity=parity)
        identity = digest(json.dumps(run_spec,sort_keys=True).encode())
        if live and not path.exists():
            continue
        with path.open() as f:
            for line in f:
                if live and not line.endswith('\n'):
                    break
                row = json.loads(line)
                uid = row['id']
                assert int(uid) % 2 == parity
                assert uid == '%06d' % int(uid) and 0 <= int(uid) < 500 and uid not in result and row['subset'] == subset
                assert row['mics'] == MICS[subset] and row['identity'] == identity
                assert len(row['inputs']) == 3 and all(len(x) == 64 for x in [*row['inputs'], row['output_sha256']])
                result[uid] = row
    if not live:
        assert sorted(result) == ['%06d' % i for i in range(500)]
    return result


def disagreements(first, second):
    assert len(first) == len(second)
    return sum(a != b for a, b in zip(first, second))


def checked_lags(row, side, n):
    record = row[side]
    for key in ('lag', 'native_lag'):
        assert len(record[key]) == n and all(type(x) is int and -8 <= x <= 8 for x in record[key])
    assert 0 <= record['ties'] <= n and 0 <= record['near'] <= n
    return record['lag'], record['native_lag']


def row_scores(row):
    m = row['mics']
    n = m * (m-1) // 2
    p, pn = checked_lags(row, 'pred', n)
    t, tn = checked_lags(row, 'ref', n)
    steps = sum(abs(x-y) for x, y in zip(p, t))
    native_steps = sum(abs(x-y) for x, y in zip(pn, tn))
    return dict(subset=row['subset'], scene=row['id'], pairs=n, steps=steps, release_steps=native_steps,
                ditd_us=steps*125/n, release_ditd_us=native_steps*125/n,
                pred_lag_disagreements=disagreements(p,pn), ref_lag_disagreements=disagreements(t,tn),
                pred_ties=row['pred']['ties'], ref_ties=row['ref']['ties'],
                pred_near=row['pred']['near'], ref_near=row['ref']['near'])


def external_comparators(subset):
    with export(subset, 'A').open() as a, export(subset, 'B').open() as b:
        locala, localb = indexed_csv(a, subset), indexed_csv(b, subset)
    public = indexed_csv(io.StringIO(author_blob(AUTHOR).decode()),subset) if subset == SETS[0] else {}
    path = ART/'outputs/spatex-ditd-20261202'/('cpu-fp32-pactinfer-%s.jsonl' % subset)
    old = {v['sample_id']:v for v in map(json.loads,path.read_text().splitlines())}
    assert set(old) == {'%06d' % i for i in range(0,500,20)}
    return locala, localb, public, old


def compare(rows, key):
    diffs, signs = [], []
    for r in rows:
        if r[key] == '': continue
        theirs = integer_bins(r[key], r['pairs'])
        diff = r['steps'] - theirs
        signs.append(diff)
        diffs.append(diff * 125 / r['pairs'])
    if not diffs:
        return None
    return dict(n=len(diffs), cpu_higher=sum(x>0 for x in signs), cpu_lower=sum(x<0 for x in signs),
                same=sum(x==0 for x in signs), cpu_minus_comparator_us=statistics.mean(diffs),
                paired_sd_us=statistics.stdev(diffs), three_sd_over_sqrt_n_us=3*statistics.stdev(diffs)/math.sqrt(len(diffs)),
                largest_abs_scene_difference_us=max(map(abs,diffs)))


def aggregate(rows, printed=None):
    def avg(key):
        return statistics.mean(r[key] for r in rows)
    def total(key):
        return sum(r[key] for r in rows if r[key] != '')
    result = dict(scenes=len(rows), pairs=total('pairs'), lag_error_steps=total('steps'),
                  independent_us=avg('ditd_us'), release_cpu_us=avg('release_ditd_us'),
                  local_A_us=avg('local_A_us'), local_B_us=avg('local_B_us'),
                  local_A_B_different_scenes=sum(r['local_A_us'] != r['local_B_us'] for r in rows),
                  cpu_vs_A=compare(rows,'local_A_us'),
                  retained_prediction_wavs=sum(bool(r['cpu_prediction_wav_artifact_path']) for r in rows),
                  forward_passes_reused=sum(r['cpu_prediction_origin']=='retained_cli_wav' for r in rows),
                  earlier_cpu_overlap_scenes=sum(r['prior_pred_disagreements']!='' for r in rows))
    for key in ['pred_lag_disagreements','ref_lag_disagreements','pred_ties','ref_ties','pred_near','ref_near',
                'prior_pred_disagreements','prior_ref_disagreements']:
        result[key] = total(key)
    result['independent_vs_release_different_scenes'] = sum(r['steps']!=r['release_steps'] for r in rows)
    if rows[0]['author_us'] != '':
        result.update(author_us=avg('author_us'), cpu_vs_author=compare(rows,'author_us'),
                      A_same_as_author=sum(integer_bins(r['local_A_us'],r['pairs']) ==
                                           integer_bins(r['author_us'], r['pairs']) for r in rows))
    if printed is not None:
        result.update(paper_printed_us=printed, independent_minus_printed_us=result['independent_us']-printed,
                      A_minus_printed_us=result['local_A_us']-printed)
    return result


def encoded_csv(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def report(groups):
    native = groups['pooled_9_10_unmatched']
    fixed = groups[SETS[0]]
    control = json.loads((HERE/'control.json').read_bytes())
    lines = ['# Full-scene dITD results', '',
             '| Condition | Scenes | Mic pairs | Independent CPU, µs | Release scorer on CPU lags, µs | Local AMP A and B, µs | Paper, µs |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,g in groups.items():
        paper = '%.2f' % g['paper_printed_us'] if 'paper_printed_us' in g else 'pooled only'
        lines.append('| %s | %d | %s | %.6f | %.6f | %.6f | %s |' %
                     (name,g['scenes'], format(g['pairs'],','),g['independent_us'],g['release_cpu_us'],g['local_A_us'],paper))
    d = native['cpu_vs_A']
    lines += ['', 'On the 1,000 native scenes, the independent and release lag implementations differed on '
              '%d enhanced and %d target pair lags. Their scene scores differed on %d scenes. '
              'The local CPU and AMP executions agreed on %d scene scores. The CPU value was higher on %d and lower on %d.'
              % (native['pred_lag_disagreements'],native['ref_lag_disagreements'],native['independent_vs_release_different_scenes'],
                 d['same'],d['cpu_higher'],d['cpu_lower']),
              '', 'The independent CPU mean differs from the printed native aggregate by %+.6f µs. The local AMP mean differs '
              'by %+.6f µs. The manuscript supplies the only author aggregate identified for native 9/10. '
              'Native scene-level attribution to the paper run requires author per-scene scores or corresponding enhanced outputs.'
              % (native['independent_minus_printed_us'],native['A_minus_printed_us']),
              '', 'The original-release fixed-four comparison agreed with %d of 500 public author scores on the fresh CPU path '
              'and %d of 500 on the local AMP exports. In the same-waveform positive control, the archived local estimates '
              'recovered %d of 500 author scores and all three scoring paths agreed on %d scenes.'
              % (fixed['cpu_vs_author']['same'],fixed['A_same_as_author'],control['saved_local_equal_public_author_scenes'],
                 control['same_bins_all_three']),
              '', 'Each CSV row identifies the paper aggregate, any public author scene value, both local evaluator exports, '
              'and the hash of the CPU prediction. A WAV path identifies retained local FP32 bytes. An empty WAV path '
              'identifies a freshly scored prediction retained as a hash and signed lags. '
              '[Per-scene comparisons](scenes.csv) · [All counts and signed differences](summary.json) · [Source provenance](README.md)']
    return '\n'.join(lines)+'\n'


def make_results(verify, live=False):
    all_rows = []
    with (HERE/'retained.csv').open() as stream:
        retained = {(r['subset'], r['scene']):r for r in csv.DictReader(stream)}
    assert len(retained) == 75
    result = {}
    local = {}
    scenes_path = HERE/'scenes.csv'
    if verify:
        local = {(r['subset'], r['scene']):r for r in csv.DictReader(scenes_path.open())}
        assert len(local) == 1500
    for subset in SETS:
        if not verify:
            a, b, author, old = external_comparators(subset)
        scenes = []
        available = raw_rows(subset,live)
        for index in range(500):
            uid = '%06d' % index
            raw = available.get(uid,{})
            row = row_scores(raw) if raw else dict(subset=subset,scene=uid,pairs=MICS[subset]*(MICS[subset]-1)//2)
            row['scoring_status'] = 'scored' if raw else 'pending'
            cached = retained.get((subset,uid),{})
            assert not cached or cached['float32_interleaved_sha256']==raw['output_sha256']
            assert raw.get('prediction_origin','fresh_cpu') in ('fresh_cpu','retained_cli_wav')
            row.update(paper_aggregate_id='table3_fixed4_variable' if subset==SETS[0] else 'table1_unmatched_9_and_10',
                       paper_aggregate_us=5.0 if subset==SETS[0] else 6.89,
                       public_author_scene_score_available=subset==SETS[0],
                       paper_prediction_bytes='unavailable',
                       local_AMP_A_B_prediction_bytes='unavailable_for_this_export',
                       cpu_prediction_origin=raw.get('prediction_origin','fresh_cpu') if raw else '',
                       cpu_prediction_f32_sha256=raw.get('output_sha256',''),
                       cpu_prediction_wav_artifact_path=cached.get('artifact_path',''),
                       cpu_prediction_wav_sha256=cached.get('wav_sha256',''))
            if verify:
                source = local[subset, uid]
                for key in ('local_A_us', 'local_B_us', 'author_us'):
                    row[key] = float(source[key]) if source[key] else ''
                for key in ('prior_pred_disagreements','prior_ref_disagreements'):
                    row[key] = int(source[key]) if source[key] else ''
            else:
                row.update(local_A_us=a[uid], local_B_us=b[uid], author_us=author.get(uid,''),
                           prior_pred_disagreements='', prior_ref_disagreements='')
                if uid in old and raw:
                    prev = old[uid]
                    assert prev['pairs'] == list(map(list,itertools.combinations(range(MICS[subset]),2)))
                    row.update(prior_pred_disagreements=disagreements(raw['pred']['lag'],prev['pred']['np64']),
                               prior_ref_disagreements=disagreements(raw['ref']['lag'],prev['tgt']['np64']))
            assert row['local_A_us'] == row['local_B_us']
            scenes.append(row)
        if not live:
            result[subset] = aggregate(scenes, 5.00 if subset==SETS[0] else None)
        all_rows.extend(scenes)
    if live:
        tmp = HERE/('scenes.%d.tmp' % os.getpid())
        tmp.write_text(encoded_csv(all_rows))
        tmp.replace(scenes_path)
        return
    result['pooled_9_10_unmatched'] = aggregate([r for r in all_rows if MICS[r['subset']] > 4], 6.89)
    csv_text = encoded_csv(all_rows)
    json_text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    summary_path = HERE/'summary.json'
    if verify:
        assert scenes_path.read_bytes() == csv_text.encode()
        assert summary_path.read_bytes() == json_text.encode()
        assert (HERE/'RESULTS.md').read_text() == report(result)
    else:
        scenes_path.write_text(csv_text)
        summary_path.write_text(json_text)
        (HERE/'RESULTS.md').write_text(report(result))
    for subset, group in result.items():
        print('%s: %d scenes, %d pairs, %.8f us, local A %.8f us' %
              (subset, group['scenes'], group['pairs'], group['independent_us'], group['local_A_us']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--live', action='store_true', help='Publish the full roster with pending CPU scores left blank.')
    args = parser.parse_args()
    make_results(args.verify, args.live)
