"""Independent re-score of the six claimed Community-1 conditions, both environments.

Run: CUDA_VISIBLE_DEVICES= nice -n 19 <env/community python> -I rescore.py <repo> <out.json>
Reads only. For every A/B output folder:
  * file list checks (test.lst, truth/, rttm/, json/, native-details/) against the expected count and each other;
  * DER (pyannote.metrics DiarizationErrorRate, collar 0, overlap scored) from the written RTTMs with the
    folder's own reference RTTMs and UEM, loaded with pyannote.database's loaders (as the benchmark does);
  * DER from the full-precision native traces (the in-memory Annotation), to reproduce the benchmark value;
  * comparison with score.json, the official CSV TOTAL and master_evaluation.csv;
  * A versus B: RTTM bytes, inodes, references, UEM, audio sources.
"""
import csv, hashlib, json, os, sys
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate
import pyannote.metrics

BASE = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2])
OUTS = (BASE / '.artifacts/outputs').resolve()
CONDS = {
    'community-5cb795bbe83fe3d6': ('AMI test SDM', 'sdm', 16, 'community-benchmark-sdm', 'community-benchmark-independent-sdm'),
    'community-8e1bef951990a094': ('AMI test IHM', 'ihm', 16, 'community-benchmark-ihm', 'community-benchmark-independent-ihm'),
    'community-c41aa5b7317d1f6c': ('AISHELL-4 test', 'aishell4', 20, 'community-benchmark-aishell4', 'community-benchmark-independent-aishell4'),
    'community-0b2c8acfb33d9a64': ('AliMeeting test channel 1', 'alimeeting', 20, 'community-benchmark-alimeeting-channel1', 'community-benchmark-independent-alimeeting-channel1'),
    'community-1d8d94a1a012022e': ('VoxConverse v0.3 test', 'voxconverse', 232, 'community-benchmark-voxconverse', 'community-benchmark-independent-voxconverse'),
    'community-27fdb75882f746ef': ('AVA-AVD test', 'ava', 54, 'community-benchmark-ava-excerpts', 'community-benchmark-independent-ava-excerpts'),
}
master = {r['condition_id']: r for r in csv.DictReader(open(BASE / 'master_evaluation.csv'))}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as s:
        for c in iter(lambda: s.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


def comps(m):
    tot = {k: 0.0 for k in ('total', 'confusion', 'missed detection', 'false alarm')}
    for _, c in m.results_:
        for k in tot: tot[k] += c[k]
    tot['DER_percent'] = 100 * (tot['confusion'] + tot['missed detection'] + tot['false alarm']) / tot['total']
    return tot


def side(folder, mode, expected):
    d = OUTS / folder
    r = dict(folder=str(d), problems=[])
    prot = d / 'protocol'
    lst = (prot / 'test.lst').read_text().split()
    r['n_list'] = len(lst); r['n_unique'] = len(set(lst))
    if len(lst) != expected or len(set(lst)) != expected: r['problems'].append('list count')
    bench = next(d.glob('Eval*.SpeakerDiarization.Benchmark.test'))
    rttms = {p.stem: p for p in (bench / 'rttm').glob('*.rttm')}
    jsons = {p.stem: p for p in (bench / 'json').glob('*.json')}
    truths = {p.stem: p for p in (prot / 'truth').glob('*.rttm')}
    nat = {p.stem: p for p in (d / 'native-details').glob('*.json')} if (d / 'native-details').is_dir() else {}
    r.update(n_rttm=len(rttms), n_json=len(jsons), n_truth=len(truths), n_native=len(nat))
    for name, s in (('rttm', rttms), ('json', jsons), ('truth', truths)):
        if set(s) != set(lst): r['problems'].append(f'{name} set differs from list')
    if nat and set(nat) != set(lst): r['problems'].append('native set differs')
    uem_all = load_uem(str(prot / 'test.uem'))
    if set(uem_all) != set(lst): r['problems'].append('uem uris differ')
    m_rttm = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    m_nat = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    empty, uri_bad, per = [], [], {}
    for uri in lst:
        raw = rttms[uri].read_bytes()
        lines = [l for l in raw.decode().splitlines() if l.strip()]
        if not lines: empty.append(uri)
        if any(l.split()[1] != uri for l in lines): uri_bad.append(uri)
        hyp = load_rttm(str(rttms[uri])).get(uri, Annotation(uri=uri))
        refs = load_rttm(str(truths[uri]))
        ref = refs[uri]
        uem = uem_all[uri]
        m_rttm(ref, hyp, uem=uem)
        per[uri] = dict(rttm_sha256=sha(rttms[uri]), truth_sha256=sha(truths[uri]), truth_target=str(truths[uri].resolve()),
                        hyp_labels=len(hyp.labels()), ref_labels=len(ref.labels()), uem=[[s.start, s.end] for s in uem],
                        audio=str(next((prot / 'audio').glob(uri + '.*')).resolve()))
        if nat:
            rec = json.loads(nat[uri].read_text())
            a = Annotation(uri=uri)
            for s, e, t, lab in rec['segments']:
                a[Segment(s, e), t] = lab
            m_nat(ref, a, uem=uem)
            c = m_nat.results_[-1][1]
            per[uri]['native_vs_recorded_components_maxabs'] = max(abs(c[k] - rec['components'][k]) for k in ('total', 'confusion', 'missed detection', 'false alarm'))
    r['empty_rttm'] = empty; r['uri_field_mismatch'] = uri_bad
    if empty: r['problems'].append('empty rttm')
    if uri_bad: r['problems'].append('uri mismatch')
    r['der_from_rttm'] = comps(m_rttm)
    r['der_from_native'] = comps(m_nat) if nat else None
    score = json.loads((d / 'score.json').read_text())
    r['score_json'] = score['DER_percent']
    import pandas as pd
    rep = pd.read_csv(d / score['official_csv'], header=[0, 1], index_col=0)
    r['csv_total_percent'] = float(rep.loc['TOTAL'][('diarization error rate', '%')])
    r['csv_sha256_ok'] = sha(d / score['official_csv']) == score['csv_sha256']
    r['protocol'] = json.loads((d / 'protocol.json').read_text())
    r['command'] = json.loads((d / 'command.json').read_text())
    r['uem_sha256'] = sha(prot / 'test.uem'); r['test_lst_sha256'] = sha(prot / 'test.lst')
    r['per_file'] = per
    r['inodes'] = {u: os.stat(rttms[u]).st_ino for u in lst}
    r['mtime_range'] = [min(os.stat(p).st_mtime for p in rttms.values()), max(os.stat(p).st_mtime for p in rttms.values())]
    if (d / 'raw-resumption.json').exists():
        rr = json.loads((d / 'raw-resumption.json').read_text())
        r['resumption'] = dict(previous=len(rr['previous_raw']), new=len(rr['new_raw']), prior_attempts=rr['prior_attempts'],
                               attempt_devices=rr.get('attempt_devices'), unusable=len(rr.get('unusable_exports', [])))
    return r


res = dict(pyannote_metrics=pyannote.metrics.__version__, python=sys.executable, conditions={})
for cid, (name, mode, n, fa, fb) in CONDS.items():
    A, B = side(fa, mode, n), side(fb, mode, n)
    row = master[cid]
    pub = float(row['published_score'])
    c = dict(dataset=name, published=pub, master_A=float(row['environment_a_score']), master_B=float(row['environment_b_score']),
             master_status=row['status'], A={k: v for k, v in A.items() if k not in ('per_file', 'inodes')},
             B={k: v for k, v in B.items() if k not in ('per_file', 'inodes')})
    for s, X in (('A', A), ('B', B)):
        nat = X['der_from_native']['DER_percent'] if X['der_from_native'] else None
        c[f'{s}_checks'] = dict(native_minus_score_json=None if nat is None else nat - X['score_json'],
                                rttm_minus_score_json=X['der_from_rttm']['DER_percent'] - X['score_json'],
                                score_json_minus_master=X['score_json'] - c[f'master_{s}'],
                                csv_minus_score_json=X['csv_total_percent'] - X['score_json'],
                                abs_diff_published_score_json=abs(X['score_json'] - pub),
                                abs_diff_published_rttm=abs(X['der_from_rttm']['DER_percent'] - pub),
                                abs_diff_published_native=None if nat is None else abs(nat - pub))
    common = sorted(set(A['per_file']) & set(B['per_file']))
    c['AB'] = dict(same_uris=set(A['per_file']) == set(B['per_file']),
                   identical_rttm_bytes=sum(A['per_file'][u]['rttm_sha256'] == B['per_file'][u]['rttm_sha256'] for u in common),
                   differing_rttm=[u for u in common if A['per_file'][u]['rttm_sha256'] != B['per_file'][u]['rttm_sha256']],
                   shared_rttm_inodes=sum(A['inodes'][u] == B['inodes'][u] for u in common),
                   same_truth_bytes=all(A['per_file'][u]['truth_sha256'] == B['per_file'][u]['truth_sha256'] for u in common),
                   same_uem=A['uem_sha256'] == B['uem_sha256'], same_list=A['test_lst_sha256'] == B['test_lst_sha256'],
                   same_audio_targets=all(A['per_file'][u]['audio'] == B['per_file'][u]['audio'] for u in common),
                   python_A=A['protocol']['python'], python_B=B['protocol']['python'], device_A=A['protocol']['device'], device_B=B['protocol']['device'],
                   rttm_mtime_A=A['mtime_range'], rttm_mtime_B=B['mtime_range'])
    c['per_file_A'] = A['per_file']; c['per_file_B'] = B['per_file']
    res['conditions'][cid] = c
    print(cid, name, 'A', A['score_json'], A['der_from_rttm']['DER_percent'], A['der_from_native'] and A['der_from_native']['DER_percent'], A['problems'],
          '| B', B['score_json'], B['der_from_rttm']['DER_percent'], B['der_from_native'] and B['der_from_native']['DER_percent'], B['problems'],
          '| AB identical', c['AB']['identical_rttm_bytes'], 'shared inodes', c['AB']['shared_rttm_inodes'], flush=True)
OUT.write_text(json.dumps(res, indent=1, default=str) + '\n')
