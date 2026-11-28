"""Independent re-check of the scored A/B runs and the GPU launcher control (claims (b), (c), item 4).

Pure standard library. Enumerates every group/attempt folder on disk (does not trust score.json or completed.json),
hashes every per-session file itself, recomputes cpWER with its own implementation (Levenshtein + brute-force speaker
permutation, word split on whitespace, segments of a speaker concatenated in start_time order) and compares.
Usage: python -I recheck_runs.py <out.json> <datapath_recheck.json>
"""
import csv
import gzip
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path('/home/yereum/speech-official-XyMSS1')
OUT = ROOT/'outputs'
MANIFEST = {'lsmix-1': 'librispeechmix_cutset_test-clean-1mix.jsonl.gz', 'lsmix-2': 'librispeechmix_cutset_test-clean-2mix.jsonl.gz',
            'lsmix-3': 'librispeechmix_cutset_test-clean-3mix.jsonl.gz'}
PUBLISHED = {'lsmix-1': 2.2, 'lsmix-2': 3.1, 'lsmix-3': 5.6}
R, B = 8, 2


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def session_id(c):
    return c['recording']['id'] if c['type'] == 'MonoCut' else c['id']


def lev(a, b):
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+(x != y)))
        prev = cur
    return prev[-1]


def streams(segs):
    out = {}
    for s in sorted(segs, key=lambda s: float(s['start_time'])):
        out.setdefault(s['speaker'], []).extend(s['words'].split())
    return out


def cpwer(ref, hyp):
    r, h = streams(ref), streams(hyp)
    rs, hs = sorted(r), sorted(h)
    n = max(len(rs), len(hs))
    rs += [None]*(n-len(rs))
    hs += [None]*(n-len(hs))
    best = None
    cache = {}
    for perm in itertools.permutations(range(n)):
        e = 0
        for i, j in enumerate(perm):
            key = (i, j)
            if key not in cache:
                cache[key] = lev(r.get(rs[i], []) if rs[i] is not None else [], h.get(hs[j], []) if hs[j] is not None else [])
            e += cache[key]
        best = e if best is None else min(best, e)
    return best, sum(len(v) for v in r.values())


def attempt_info(att, cuts_expected=None):
    info = dict(path=str(att), completed=(att/'completed.json').is_file(), failed=(att/'failed.json').is_file())
    ref = att/'reference.jsonl.gz'
    lines = gzip.open(ref, 'rt').read().splitlines() if ref.is_file() else []
    info['cut_ids'] = [json.loads(l)['id'] for l in lines]
    info['reference_decompressed_sha256'] = hashlib.sha256(gzip.open(ref).read()).hexdigest() if lines else None
    info['reference_file_sha256'] = sha(ref) if ref.is_file() else None
    rt = json.loads((att/'runtime.json').read_text()) if (att/'runtime.json').is_file() else {}
    info['runtime'] = {k: rt.get(k) for k in ['python', 'code', 'source_modified', 'device', 'inputs', 'checkpoint', 'wheel_lock_sha256']}
    info['runtime']['packages'] = rt.get('packages')
    info['runtime']['installation_python'] = (rt.get('installation') or {}).get('python')
    info['inputs_hash_matches_reference'] = rt.get('inputs') == info['reference_file_sha256']
    log = (att/'decode.log').read_text(errors='replace') if (att/'decode.log').is_file() else ''
    info['log_bytes'] = len(log)
    info['log_all_weights_used'] = 'All model checkpoint weights were used when initializing DixtralForConditionalGeneration.' in log
    info['log_all_weights_initialized'] = 'All the weights of DixtralForConditionalGeneration were initialized from the model checkpoint' in log
    m = re.findall(r"Metrics (\{.*\})", log)
    info['log_metrics'] = m[-1][:400] if m else None
    info['log_traceback'] = 'Traceback (most recent call last)' in log
    info['log_world'] = re.findall(r'(world_size|WORLD_SIZE)\W+(\d+)', log)[:3]
    hc = att/'hydra/.hydra/config.yaml'
    info['hydra_sha256'] = sha(hc) if hc.is_file() else None
    info['hydra_text'] = hc.read_text() if hc.is_file() else ''
    info['hydra_overrides'] = (att/'hydra/.hydra/overrides.yaml').read_text() if (att/'hydra/.hydra/overrides.yaml').is_file() else ''
    scores = list((att/'decode').rglob('all_session_wer.csv')) if (att/'decode').is_dir() else []
    info['n_csv'] = len(scores)
    files, rows = {}, {}
    if scores:
        score = scores[0]
        for row in csv.DictReader(score.open()):
            rows[row['session_id']] = {k: row[k] for k in ['cp_errors', 'cp_length', 'cp_insertions', 'cp_deletions', 'cp_substitutions',
                                                         'cp_missed_speaker', 'cp_falarm_speaker', 'cp_scored_speaker', 'cp_assignment']}
        for d in sorted((score.parent/'wer').iterdir()):
            files[d.name] = {f.name: sha(f) for f in sorted(d.iterdir())}
        info['wer_dir'] = str(score.parent/'wer')
    info['files'] = files
    info['rows'] = rows
    info['mtime_first_last'] = None
    if files:
        ts = [f.stat().st_mtime for f in (att/'decode').rglob('*') if f.is_file()]
        info['mtime_first_last'] = [min(ts), max(ts)]
    return info


def score_dir(wer_dir, sessions):
    tot_e = tot_n = 0
    per = {}
    for s in sessions:
        ref = json.loads((Path(wer_dir)/s/'ref.json').read_text())
        hyp = json.loads((Path(wer_dir)/s/'tcp_wer_hyp.json').read_text())
        e, n = cpwer(ref, hyp)
        per[s] = (e, n)
        tot_e += e
        tot_n += n
    return tot_e, tot_n, per


def run(key, role, cuts):
    folder = OUT/f'dixtral-asr-torch210-{key}-{role}'
    groups = sorted(folder.glob('group-*'))
    res = dict(folder=str(folder), n_group_dirs=len(groups), attempts={})
    seen, files, rows, my_e, my_n, csv_e, csv_n = {}, {}, {}, 0, 0, 0, 0
    pythons, sources, devices, torches, logs_ok, trace = set(), set(), set(), set(), True, False
    hydra_variants = {}
    windows = []
    for g in groups:
        atts = sorted(g.glob('attempt-*'))
        res['attempts'][g.name] = [a.name for a in atts]
        complete = [a for a in atts if (a/'completed.json').is_file()]
        assert len(complete) == 1, (g, atts)
        info = attempt_info(complete[0])
        start = int(g.name.split('-')[1])
        exp = [c['id'] for c in cuts[start:start+len(info['cut_ids'])]]
        assert info['cut_ids'] == exp, g
        pythons.add(info['runtime']['python'])
        sources.add(info['runtime']['source_modified'])
        devices.add(info['runtime']['device'])
        torches.add(json.dumps(info['runtime']['packages'], sort_keys=True))
        logs_ok &= info['log_all_weights_used'] and info['log_all_weights_initialized'] and info['inputs_hash_matches_reference'] and info['n_csv'] == 1
        trace |= info['log_traceback']
        txt = re.sub(r'/home/yereum/speech-official-XyMSS1/outputs/[^\s\]\'"]+', '<PATH>', info['hydra_text'])
        hydra_variants.setdefault(hashlib.sha256(txt.encode()).hexdigest(), txt)
        windows.append(info['mtime_first_last'])
        for s in info['files']:
            assert s not in seen, (s, g)
            seen[s] = g.name
        files.update(info['files'])
        rows.update(info['rows'])
        e, n, _ = score_dir(info['wer_dir'], list(info['files']))
        my_e += e
        my_n += n
        csv_e += sum(int(r['cp_errors']) for r in info['rows'].values())
        csv_n += sum(int(r['cp_length']) for r in info['rows'].values())
        res.setdefault('extra_attempts', []).extend([a.name+'@'+g.name for a in atts if a not in complete])
    res.update(sessions=len(seen), sessions_match_manifest=set(seen) == {session_id(c) for c in cuts},
               pythons=sorted(pythons), source_modified=sorted(map(str, sources)), devices=sorted(devices),
               package_sets=sorted(torches), logs_ok=logs_ok, any_traceback=trace, hydra_variants=len(hydra_variants),
               hydra_example=list(hydra_variants.values())[0][:3000],
               decode_window=[min(w[0] for w in windows), max(w[1] for w in windows)],
               my_cp_errors=my_e, my_cp_length=my_n, my_cpwer=100*my_e/my_n, csv_cp_errors=csv_e, csv_cp_length=csv_n,
               csv_cpwer=100*csv_e/csv_n)
    res['abs_diff_published'] = abs(res['my_cpwer'] - PUBLISHED[key])
    sc = json.loads((folder/'score.json').read_text())
    res['score_json'] = {k: sc[k] for k in ['cp_errors', 'cp_length', 'cpWER_percent', 'cuts']}
    return res, files, rows


def control(key, cuts, a_files, a_rows, datapath):
    folder = OUT/f'dixtral-launcher-control-dixtral-asr-torch210-{key}-primary'
    pairs = [cuts[i:i+B] for i in range(0, len(cuts), B)]
    res = dict(folder=str(folder), ranks=[])
    seen = {}
    all_identical = True
    for p in range(R):
        shard = [c['id'] for b in pairs[p::R] for c in b]
        rank = dict(rank=p, attempts=[])
        for att in sorted((folder/f'rank-{p}').glob('attempt-*')):
            info = attempt_info(att)
            same = sum(a_files.get(s) == f for s, f in info['files'].items())
            same_rows = sum(a_rows.get(s) == r for s, r in info['rows'].items())
            rank['attempts'].append(dict(
                attempt=att.name, completed=info['completed'], failed=info['failed'], cuts=len(info['cut_ids']),
                shard_rule_ok=info['cut_ids'] == shard,
                reference_equals_cpu_datapath_shard=info['reference_decompressed_sha256'] == datapath[key]['control_shard_reference_decompressed_sha256'][str(p)],
                runtime=info['runtime'], inputs_hash_matches_reference=info['inputs_hash_matches_reference'],
                log_all_weights_used=info['log_all_weights_used'], log_all_weights_initialized=info['log_all_weights_initialized'],
                log_traceback=info['log_traceback'], log_metrics=info['log_metrics'], sessions=len(info['files']),
                sessions_identical_files_to_A=same, sessions_identical_csv_rows_to_A=same_rows,
                file_names=sorted({n for v in info['files'].values() for n in v}), mtime_first_last=info['mtime_first_last'],
                hydra_text=re.sub(r'/home/yereum/speech-official-XyMSS1/outputs/[^\s\]\'"]+', '<PATH>', info['hydra_text'])))
            if info['completed']:
                for s in info['files']:
                    assert s not in seen, s
                    seen[s] = p
                all_identical &= same == len(info['files']) == len(shard) and same_rows == len(shard)
        res['ranks'].append(rank)
    res['sessions_completed_once'] = len(seen)
    res['every_session_once'] = set(seen) == {session_id(c) for c in cuts} and len(seen) == len(cuts)
    res['all_completed_files_identical_to_A'] = all_identical
    return res


if __name__ == '__main__':
    datapath = json.loads(Path(sys.argv[2]).read_text())
    out = {}
    for key in ['lsmix-1', 'lsmix-2', 'lsmix-3']:
        cuts = [json.loads(l) for l in gzip.open(ROOT/'data/manifests/librispeechmix'/MANIFEST[key], 'rt')]
        a, a_files, a_rows = run(key, 'primary', cuts)
        b, b_files, b_rows = run(key, 'independent', cuts)
        ab = dict(files_identical_sessions=sum(a_files.get(s) == f for s, f in b_files.items()), sessions=len(b_files),
                  csv_rows_identical=sum(a_rows.get(s) == r for s, r in b_rows.items()),
                  differing=sorted(s for s in set(a_files) | set(b_files) if a_files.get(s) != b_files.get(s))[:20])
        ctl = control(key, cuts, a_files, a_rows, datapath)
        out[key] = dict(A=a, B=b, A_vs_B=ab, control=ctl)
        print(key, 'A', a['my_cpwer'], a['csv_cpwer'], a['score_json']['cpWER_percent'], 'B', b['my_cpwer'], 'AB', ab['files_identical_sessions'],
              'ctl', ctl['every_session_once'], ctl['all_completed_files_identical_to_A'], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1)+'\n')
