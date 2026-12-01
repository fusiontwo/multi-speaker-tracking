"""Re-audit 2026-12-01: independent re-score of stored official DiCoW outputs with meeteval tcpWER, collar 5 s.

Run in the official environment (meeteval 0.4.2, pinned by the release's requirements.txt), read-only:
    nice -n 10 .artifacts/env/dicow-official-torch270/bin/python -I -B audit/reaudit-dicow-20261201/scripts/rescore_tcpwer.py BASE OUT.json RUN...

For each RUN and installation (a, b): the session list is taken from the registered condition manifest (not from the csv), each
session's wer/<id>/ref.json and tcp_wer_hyp.json are read from the decode attempt named by the tree record, scored with
meeteval.wer.tcpwer(collar=5) (an empty hypothesis scores as all reference words deleted, as the release's dummy segment does), and
the per-session errors/length and the totals are compared with all_session_wer.csv, the tree record and the A/B record. Also: are
a's and b's hypothesis files byte-identical per session.
"""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import meeteval

base = Path(sys.argv[1]).resolve()
root = (base/'.artifacts').resolve()
out_path = Path(sys.argv[2])
runs = sys.argv[3:]
STEMS = {'lsmix-3': 'librispeechmix/librispeechmix_cutset_test-clean-3mix', 'libri2-both': 'librimix/librimix_cutset_libri2mix_test-clean_noisy',
         'libri2-clean': 'librimix/librimix_cutset_libri2mix_test-clean', 'libri3-clean': 'librimix/librimix_cutset_libri3mix_test-clean'}


def session_ids(manifest):
    ids = []
    with gzip.open(manifest, 'rt') as s:
        for line in s:
            c = json.loads(line)
            ids.append(c['id'] if c['type'] == 'MixedCut' else c['recording']['id'])
    return ids


def score(wer_dir, sid):
    ref = meeteval.io.load(wer_dir/sid/'ref.json')
    hyp_raw = json.loads((wer_dir/sid/'tcp_wer_hyp.json').read_bytes())
    nref = sum(len(str(s['words']).split()) for s in ref)
    if not hyp_raw:
        return [nref, nref], True
    hyp = meeteval.io.load(wer_dir/sid/'tcp_wer_hyp.json')
    res = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=5)
    (k, r), = res.items()
    assert k == sid, (k, sid)
    return [int(r.errors), int(r.length)], False


report = {'meeteval_version': meeteval.__version__ if hasattr(meeteval, '__version__') else None, 'collar': 5, 'runs': {}}
for run in runs:
    split = run.removeprefix('dicow-').split('-oracle')[0].split('-diar')[0]
    manifest = root/'data/manifests'/(STEMS[split] + '.jsonl.gz')
    sids = session_ids(manifest)
    entry = {'manifest': str(manifest), 'sessions': len(sids)}
    hyps = {}
    for side, sfx in (('a', ''), ('b', '-b')):
        T = json.loads((base/f'evidence/inputs/dicow-official-tree-condition-{side}-{run}.json').read_bytes())
        R = json.loads((base/f'evidence/inputs/dicow-official-full{sfx}-{run}.json').read_bytes())
        table = Path(T['official_all_session_wer'])
        wer_dir = table.parent/'wer'
        csv_rows = {r['session_id']: r for r in csv.DictReader(table.open())}
        mism, empty, per = [], 0, {}
        for sid in sids:
            (e, n), was_empty = score(wer_dir, sid)
            empty += was_empty
            per[sid] = [e, n]
            row = csv_rows.get(sid)
            if row is None or [int(float(row['tcp_errors'])), int(float(row['tcp_length']))] != [e, n]:
                mism.append(sid)
        E, N = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
        hyps[side] = {sid: hashlib.sha256((wer_dir/sid/'tcp_wer_hyp.json').read_bytes()).hexdigest() for sid in sids}
        entry[side] = dict(attempt=T['official_attempt'], all_session_wer=str(table), rescored_errors=E, rescored_length=N,
                           rescored_tcpWER_percent=100*E/N, csv_sessions=len(csv_rows), sessions_differing_from_csv=len(mism),
                           first_differing=mism[:5], empty_hypotheses=empty,
                           record_errors=R['tcp_errors'], record_length=R['tcp_length'], record_tcpWER_percent=R['tcpWER_percent'],
                           tree_sessions_equal=(per == {k: list(v) for k, v in T['sessions'].items()}),
                           totals_equal_record=([E, N] == [R['tcp_errors'], R['tcp_length']]),
                           tcpWER_abs_diff_vs_record=abs(100*E/N - R['tcpWER_percent']))
        print(run, side, E, N, 100*E/N, 'record', R['tcpWER_percent'], 'csv mismatches', len(mism), 'empty hyp', empty, flush=True)
    entry['a_b_hypotheses_byte_identical_sessions'] = sum(hyps['a'][s] == hyps['b'][s] for s in sids)
    report['runs'][run] = entry
out_path.write_text(json.dumps(report, indent=1) + '\n')
