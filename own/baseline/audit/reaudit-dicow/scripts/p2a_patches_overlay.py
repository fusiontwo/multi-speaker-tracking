"""Independent DiCoW re-audit, phase 2a: output-level adversarial cases for amendment v3 on COPIES of the official outputs.

    python3 p2a_patches_overlay.py SANDBOX_PACKAGE_ROOT OUT_JSON

SANDBOX_PACKAGE_ROOT is a sandbox copy with the v3 patches applied whose `.artifacts` is still the symlink to the real artifacts;
this script replaces that symlink (in the sandbox only) by an OVERLAY directory: every top-level artifact entry is a symlink to
the real one, except outputs/ and data/manifests/ami/ (directories of per-entry symlinks) and the two AMI SDM oracle official
decode folders, which are byte COPIES (rsync) of the real attempts. In the copies and in the sandbox's records of that run,
the real artifacts prefix is rewritten to the overlay's (command.json, decode.log's first line, all_session_wer.csv paths;
records re-hashed and re-bound), so the relocated measurement is the real one, unchanged in content. Each case then tampers
with the COPIES only and runs (1) the patched dicow_official_evidence and (2) the re-score program DICOW_RESCORE taken verbatim
from the patched tools/acceptance_test.py, with installation a's official interpreter. Nothing under the real artifacts or the
real package is written: every write target is checked to resolve inside the sandbox. CUDA hidden.
"""
import ast
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

P = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
REAL = '/home/yereum/speech-official-XyMSS1'
assert not str(P).startswith('/home/yereum/proj/multi-speaker/own/baseline'), 'sandbox only'
OV = P/'.artifacts'
RUN = 'dicow-ami-sdm-oracle-ctc-native'
INP = P/'evidence/inputs'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def inside(p):
    p = os.path.realpath(p)
    assert p.startswith(str(P) + os.sep), f'write outside the sandbox refused: {p}'
    return Path(p)


def build():
    if OV.is_symlink():
        OV.unlink()
    if OV.exists():
        return
    OV.mkdir()
    for e in sorted(os.listdir(REAL)):
        if e in ('outputs', 'data'):
            continue
        os.symlink(f'{REAL}/{e}', OV/e)
    (OV/'outputs').mkdir()
    for e in sorted(os.listdir(f'{REAL}/outputs')):
        if e in (f'dicow-official-tree-condition-a-{RUN}', f'dicow-official-tree-condition-b-{RUN}'):
            continue
        os.symlink(f'{REAL}/outputs/{e}', OV/'outputs'/e)
    for side in 'ab':
        name = f'dicow-official-tree-condition-{side}-{RUN}'
        subprocess.run(['rsync', '-a', f'{REAL}/outputs/{name}/', str(inside(OV/'outputs') / name) + '/'], check=True)
    (OV/'data').mkdir()
    for e in sorted(os.listdir(f'{REAL}/data')):
        if e != 'manifests':
            os.symlink(f'{REAL}/data/{e}', OV/'data'/e)
    (OV/'data/manifests').mkdir()
    for e in sorted(os.listdir(f'{REAL}/data/manifests')):
        if e != 'ami':
            os.symlink(f'{REAL}/data/manifests/{e}', OV/'data/manifests'/e)
    (OV/'data/manifests/ami').mkdir()
    for e in sorted(os.listdir(f'{REAL}/data/manifests/ami')):
        os.symlink(f'{REAL}/data/manifests/ami/{e}', OV/'data/manifests/ami'/e)


def relocate_text(path, first_line_only=False):
    path = inside(path)
    text = path.read_text(errors='replace')
    if first_line_only:
        head, sep, rest = text.partition('\n')
        text = head.replace(REAL, str(OV)) + sep + rest
    else:
        text = text.replace(REAL, str(OV))
    path.write_text(text)


def walk(o):
    if isinstance(o, dict):
        return {k: walk(v) for k, v in o.items()}
    if isinstance(o, list):
        return [walk(v) for v in o]
    return o.replace(REAL, str(OV)) if isinstance(o, str) else o


def records():
    return {k: INP/f for k, f in dict(Ra=f'dicow-official-full-{RUN}.json', Rb=f'dicow-official-full-b-{RUN}.json',
                                       Ta=f'dicow-official-tree-condition-a-{RUN}.json', Tb=f'dicow-official-tree-condition-b-{RUN}.json',
                                       La=f'dicow-launcher-batch-{RUN}.json', Lb=f'dicow-launcher-batch-b-{RUN}.json').items()}


def table_of(side):
    return Path(json.loads(records()['T' + side].read_bytes())['official_all_session_wer'])


def reseal(side):
    """re-hash this side's all_session_wer.csv into its tree record and re-bind the tree record into the A/B record"""
    r = records()
    t = json.loads(r['T' + side].read_bytes())
    t['official_all_session_wer_sha256'] = sha(t['official_all_session_wer'])
    inside(r['T' + side]).write_text(json.dumps(t, indent=1, sort_keys=True) + '\n')
    f = json.loads(r['R' + side].read_bytes())
    f['evidence_sha256'] = {str(r['T' + side].relative_to(P)): sha(r['T' + side])}
    inside(r['R' + side]).write_text(json.dumps(f, indent=1) + '\n')


def relocate():
    for side in 'ab':
        folder = OV/'outputs'/f'dicow-official-tree-condition-{side}-{RUN}'
        for att in folder.glob('attempt-*'):
            if (att/'command.json').is_file():
                relocate_text(att/'command.json')
            if (att/'decode.log').is_file():
                relocate_text(att/'decode.log', first_line_only=True)
            for t in att.rglob('all_session_wer.csv'):
                relocate_text(t)
    for k, p in records().items():
        inside(p).write_text(json.dumps(walk(json.loads(p.read_bytes())), indent=1, sort_keys=k.startswith('T')) + '\n')
    for side in 'ab':
        reseal(side)


SNAP = {}


def snapshot():
    """bytes of every file a case may change (records, the copies' tables/logs/session files, the AMI SDM manifest link)"""
    SNAP.clear()
    for p in records().values():
        SNAP[p] = p.read_bytes()
    for side in 'ab':
        folder = OV/'outputs'/f'dicow-official-tree-condition-{side}-{RUN}'
        for p in folder.rglob('*'):
            if p.is_file():
                SNAP[p] = p.read_bytes()


def restore():
    for side in 'ab':
        folder = OV/'outputs'/f'dicow-official-tree-condition-{side}-{RUN}'
        for p in folder.rglob('*'):
            if p.is_file() and p not in SNAP:
                inside(p).unlink()
    for p, data in SNAP.items():
        if not p.is_file() or p.read_bytes() != data:
            inside(p).parent.mkdir(parents=True, exist_ok=True)
            inside(p).write_bytes(data)
    m = OV/'data/manifests/ami/ami-sdm_cutset_test.jsonl.gz'
    if not m.is_symlink():
        inside(m).unlink()
        os.symlink(f'{REAL}/data/manifests/ami/ami-sdm_cutset_test.jsonl.gz', m)


ENV_A = str(OV/'env/dicow-official-torch270/bin/python')
acc = (P/'tools/acceptance_test.py').read_text()
RESCORE = ast.literal_eval(acc.split('DICOW_RESCORE = ', 1)[1].split('\n"""\n', 1)[0] + '\n"""')
CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1] + '/tools')
import publish_protocol_audit as p
commit = json.loads(open(sys.argv[1] + '/locks/sources.json').read())['ts-asr']['commit']
r = p.dicow_official_evidence(sys.argv[2], commit)
print(json.dumps(dict(problems=r['problems'], a=r.get('a'), b=r.get('b'))))
"""


def evidence():
    d = subprocess.run(['nice', '-n', '10', sys.executable, '-c', CHILD, str(P), RUN], cwd=P, capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    return json.loads(d.stdout.strip().splitlines()[-1]) if d.returncode == 0 else dict(problems=['CRASH ' + d.stderr[-300:]])


def rescore(side='a'):
    """the acceptance check as written: re-score from the stored files, compare with the csv and the tree record's totals"""
    t = json.loads(records()['T' + side].read_bytes())
    d = subprocess.run(['nice', '-n', '10', ENV_A, '-I', '-c', RESCORE, t['official_all_session_wer']], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    got = json.loads(d.stdout.strip().splitlines()[-1]) if d.returncode == 0 and d.stdout.strip() else {}
    ok = (got.get('sessions') == len(t['sessions']) and got.get('n_differing') == 0
          and [got.get('errors'), got.get('length')] == [t['tcp_errors'], t['tcp_length']])
    return dict(ok=ok, got=got, stderr=d.stderr[-200:] if d.returncode else '')


def session_files(side='a'):
    return table_of(side).parent/'wer'


def edit_csv(side, change):
    t = table_of(side)
    rows = list(csv.DictReader(t.open()))
    fields = list(rows[0].keys())
    change(rows)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    inside(t).write_text(buf.getvalue())


def consistent_session_change(side, session, d_errors):
    """change one session's tcp_errors in the csv and every record total so that the records agree with the csv"""
    def change(rows):
        for r in rows:
            if r['session_id'] == session:
                r['tcp_errors'] = str(float(r['tcp_errors']) + d_errors)
    edit_csv(side, change)
    r = records()
    t = json.loads(r['T' + side].read_bytes())
    t['sessions'][session][0] += d_errors
    t['tcp_errors'] += d_errors
    t['per_session_sums'][0] += d_errors
    wer = t['tcp_errors'] / t['tcp_length']
    t['official_metrics'] = {k: (wer if k.endswith('_tcp_wer') else t['tcp_errors'] if k.endswith('_tcp_errors') else v) for k, v in t['official_metrics'].items()}
    t['tcpWER_percent'] = 100*wer
    inside(r['T' + side]).write_text(json.dumps(t, indent=1, sort_keys=True) + '\n')
    f = json.loads(r['R' + side].read_bytes())
    f.update(tcp_errors=t['tcp_errors'], tcpWER_percent=t['tcpWER_percent'])
    inside(r['R' + side]).write_text(json.dumps(f, indent=1) + '\n')
    reseal(side)
    return t['tcpWER_percent']


def drop_hyp_segment(side, session):
    p = session_files(side)/session/'tcp_wer_hyp.json'
    segs = json.loads(p.read_bytes())
    inside(p).write_text(json.dumps(segs[1:]))
    return segs[0]


def forged_session(side, session):
    """full forgery of one session: drop a hypothesis segment, re-score that session with meeteval, write the new counts into the
    csv and every record (only decode.log's Metrics line still shows the decode's own totals)"""
    drop_hyp_segment(side, session)
    w = session_files(side)/session
    prog = ("import meeteval,json,sys; r=meeteval.io.load(sys.argv[1]); h=meeteval.io.load(sys.argv[2]);"
            "(_,x),=meeteval.wer.tcpwer(reference=r,hypothesis=h,collar=5).items(); print(json.dumps([x.errors,x.length]))")
    e, n = json.loads(subprocess.check_output([ENV_A, '-I', '-c', prog, str(w/'ref.json'), str(w/'tcp_wer_hyp.json')], text=True,
                                              env=dict(os.environ, CUDA_VISIBLE_DEVICES='')))
    old = [r for r in csv.DictReader(table_of(side).open()) if r['session_id'] == session][0]
    return consistent_session_change(side, session, e - int(float(old['tcp_errors'])))


def forged_session_and_launcher(side, session):
    """O03 plus the launcher record's single-process value made consistent (what an even-count run would not even need)"""
    new = forged_session(side, session)
    p = records()['L' + side]
    d = json.loads(p.read_bytes())
    d['tcpWER_percent_single_process'] = new
    inside(p).write_text(json.dumps(d, indent=1) + '\n')
    return new


def log_only_command(side):
    t = json.loads(records()['T' + side].read_bytes())
    log = Path(t['official_log'])
    inside(log).write_text(log.read_text().split('\n', 1)[0] + '\n')


def duplicate_session(side):
    edit_csv(side, lambda rows: rows.append(dict(rows[0])))
    reseal(side)


def manifest_cut_removed():
    m = OV/'data/manifests/ami/ami-sdm_cutset_test.jsonl.gz'
    lines = gzip.open(m, 'rt').read().splitlines()
    m.unlink()
    with gzip.open(inside(m), 'wt') as s:
        s.write('\n'.join(lines[:-1]) + '\n')


S = 'sdm_TS3003d'
cases = [
    ('O00 relocated copies, unchanged (baseline)', 'accept', 'accept', lambda: None),
    ('O01 one hypothesis segment removed in a copy (csv and records untouched)', 'accept', 'reject', lambda: drop_hyp_segment('a', S)),
    ('O02 all_session_wer.csv +3 errors in one session, records made consistent, hypothesis files untouched', 'accept', 'reject',
     lambda: consistent_session_change('a', S, 3)),
    ('O03 full forgery: hypothesis segment removed, csv and records re-computed (only the log Metrics line disagrees)', 'reject', 'accept',
     lambda: forged_session('a', S)),
    ('O03b full forgery as O03, launcher single-process value made consistent', 'reject', 'accept',
     lambda: forged_session_and_launcher('a', S)),
    ('O04 one session tcp_wer_hyp.json deleted', 'accept', 'reject', lambda: (session_files('a')/S/'tcp_wer_hyp.json').unlink()),
    ('O05 duplicate session row in all_session_wer.csv (re-hashed)', 'reject', 'reject', lambda: duplicate_session('a')),
    ('O06 decode.log holds only the COMMAND line (no process output, no Metrics line)', 'reject', 'accept', lambda: log_only_command('a')),
    ('O07 condition manifest with its last cut removed', 'reject', 'accept', manifest_cut_removed),
]


build()
if not (OV/'.relocated').exists():
    relocate()
    (OV/'.relocated').write_text('records and copies relocated to the overlay\n')
results = []
only = sys.argv[3:]
for name, want_ev, want_rs, mutate in cases:
    if only and not any(name.startswith(o) for o in only):
        continue
    snapshot()
    try:
        info = mutate()
        ev = evidence()
        rs = rescore('a')
    finally:
        restore()
    got_ev = 'reject' if ev['problems'] else 'accept'
    got_rs = 'accept' if rs['ok'] else 'reject'
    combined = 'reject' if (ev['problems'] or not rs['ok']) else 'accept'
    item = dict(case=name, evidence_expected=want_ev, evidence_got=got_ev, rescore_expected=want_rs, rescore_got=got_rs,
                acceptance_combined=combined, problems=ev['problems'][:3], rescore=rs['got'], rescore_stderr=rs['stderr'], info=info)
    results.append(item)
    print(name, '| evidence', got_ev, '(want', want_ev + ') | re-score', got_rs, '(want', want_rs + ') | combined', combined,
          ev['problems'][:1], rs['got'].get('n_differing'), flush=True)
OUT.write_text(json.dumps(dict(sandbox=str(P), overlay=str(OV), cases=results), indent=1, default=str) + '\n')
