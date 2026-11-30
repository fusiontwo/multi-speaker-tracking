"""Independent DiCoW re-audit, phase 2b part 2 (copy of p2b_patches_overlay.py for v5 as applied at 61b380d90; adds acceptance's v5 re-score of the launcher mini decode's own session against its own table, P2B-m2): output-level adversarial cases on COPIES of the official outputs of
AMI SDM DiariZen (decode attempts a/b and the launcher folders dicow-launcher-batch-{a,b}-ami-sdm, which also hold the AMI SDM
oracle mini decode), plus the P2A-m3 physical-separation cases.

    python3 p2b_patches_overlay.py SANDBOX_PACKAGE_ROOT OUT_JSON [CASE-PREFIX ...]

SANDBOX_PACKAGE_ROOT: a sandbox copy with v4 applied and committed; its `.artifacts` symlink is replaced (in the sandbox only) by an
OVERLAY directory whose entries are symlinks to the real artifacts, except outputs/, data/, env/ and src/ (directories of per-entry
symlinks) and the copied folders above (rsync byte copies). In the copies and in the sandbox's records of AMI SDM DiariZen (A/B,
tree, driver, launcher) and AMI SDM oracle launcher records, the real artifacts prefix is rewritten to the overlay's (records
re-bound), so the relocated measurement is the real one, unchanged in content. Each case tampers with COPIES only and runs (1) the
patched dicow_official_evidence, (2) acceptance's DICOW_RESCORE and (3) acceptance's DICOW_SESSION_RESCORE (both taken verbatim
from the patched tools/acceptance_test.py) with installation a's official interpreter. Every write target is checked to resolve
inside the sandbox. Nothing under the real artifacts or the real package is written. CUDA hidden.
"""
import ast
import csv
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
RUN, ORACLE = 'dicow-ami-sdm-diar-direct-ctc-native', 'dicow-ami-sdm-oracle-ctc-native'
INP = P/'evidence/inputs'
COPIED = [f'dicow-official-tree-condition-a-{RUN}', f'dicow-official-tree-condition-b-{RUN}', 'dicow-launcher-batch-a-ami-sdm',
          'dicow-launcher-batch-b-ami-sdm']
TREE_A, TREE_B = 'ts-asr-pristine-4f100c039dd1', 'ts-asr-pristine-4f100c039dd1-b'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def inside(p):
    p = os.path.realpath(p)
    assert p.startswith(str(P) + os.sep), f'write outside the sandbox refused: {p}'
    return Path(p)


def linkdir(sub, skip=()):
    (OV/sub).mkdir(parents=True)
    for e in sorted(os.listdir(f'{REAL}/{sub}')):
        if e not in skip:
            os.symlink(f'{REAL}/{sub}/{e}', OV/sub/e)


def build():
    if OV.is_symlink():
        OV.unlink()
    if OV.exists():
        return
    OV.mkdir()
    for e in sorted(os.listdir(REAL)):
        if e not in ('outputs', 'data', 'env', 'src'):
            os.symlink(f'{REAL}/{e}', OV/e)
    linkdir('outputs', skip=COPIED)
    for name in COPIED:
        subprocess.run(['rsync', '-a', f'{REAL}/outputs/{name}/', str(inside(OV/'outputs')/name) + '/'], check=True)
    linkdir('data', skip=('manifests',))
    linkdir('data/manifests')
    linkdir('env')
    linkdir('src')


def walk(o):
    if isinstance(o, dict):
        return {k: walk(v) for k, v in o.items()}
    if isinstance(o, list):
        return [walk(v) for v in o]
    return o.replace(REAL, str(OV)) if isinstance(o, str) else o


def rec(kind, side, run=RUN):
    sfx = '-b' if side == 'b' else ''
    return INP/{'R': f'dicow-official-full{sfx}-{run}.json', 'T': f'dicow-official-tree-condition-{side}-{run}.json',
                'D': f'dicow-official-diarizen-driver{sfx}-{run}.json', 'L': f'dicow-launcher-batch{sfx}-{run}.json'}[kind]


def jload(p):
    return json.loads(Path(p).read_bytes())


def jsave(p, d, sort=False):
    inside(p).write_text(json.dumps(d, indent=1, sort_keys=sort) + '\n')


def relocate_text(path, first_line_only=False):
    text = Path(path).read_text(errors='replace')
    if first_line_only:
        head, sep, rest = text.partition('\n')
        text = head.replace(REAL, str(OV)) + sep + rest
    else:
        text = text.replace(REAL, str(OV))
    inside(path).write_text(text)


def reseal(side):
    t = jload(rec('T', side))
    t['official_all_session_wer_sha256'] = sha(t['official_all_session_wer'])
    jsave(rec('T', side), t, sort=True)
    r = jload(rec('R', side))
    r['evidence_sha256'] = {str(rec('T', side).relative_to(P)): sha(rec('T', side))}
    jsave(rec('R', side), r)


def relocate():
    for name in COPIED[:2]:
        for att in (OV/'outputs'/name).glob('attempt-*'):
            if (att/'command.json').is_file():
                relocate_text(att/'command.json')
            if (att/'decode.log').is_file():
                relocate_text(att/'decode.log', first_line_only=True)
            for t in att.rglob('all_session_wer.csv'):
                relocate_text(t)
    for side in 'ab':
        for kind in 'RTDL':
            p = rec(kind, side)
            jsave(p, walk(jload(p)), sort=kind == 'T')
        p = rec('L', side, ORACLE)
        jsave(p, walk(jload(p)))
    for side in 'ab':
        reseal(side)


SNAP = {}


def snapshot():
    SNAP.clear()
    for p in INP.glob('*.json'):
        SNAP[p] = p.read_bytes()
    for name in COPIED:
        for p in (OV/'outputs'/name).rglob('*'):
            if p.is_file() and not p.is_symlink():
                SNAP[p] = p.read_bytes()
    SNAP['links'] = {e: os.readlink(OV/sub/e) for sub in ('env', 'src') for e in os.listdir(OV/sub) if (OV/sub/e).is_symlink()}


def restore():
    for name in COPIED:
        for p in list((OV/'outputs'/name).rglob('*')):
            if (p.is_file() or p.is_symlink()) and p not in SNAP:
                inside(p.parent)  # the folder is in the sandbox
                p.unlink()
    for name in COPIED:  # hard-link replacements: rewrite every snapshotted file as an own copy again
        pass
    for p, data in SNAP.items():
        if p == 'links':
            continue
        if not p.is_file() or p.read_bytes() != data or os.stat(p).st_nlink > 1:
            if p.exists() or p.is_symlink():
                inside(p.parent)
                p.unlink()
            inside(p.parent).mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    for sub in ('env', 'src'):
        for e in os.listdir(OV/sub):
            q = OV/sub/e
            want = SNAP['links'].get(e) if sub in ('env', 'src') else None
            if want is not None and (not q.is_symlink() or os.readlink(q) != want):
                if q.is_symlink() or q.is_file():
                    inside(q.parent)
                    q.unlink()
                elif q.is_dir():
                    shutil.rmtree(inside(q))
                os.symlink(want, q)


acc = (P/'tools/acceptance_test.py').read_text()
RESCORE = ast.literal_eval(acc.split('DICOW_RESCORE = ', 1)[1].split('\n"""\n', 1)[0] + '\n"""')
SESSION = ast.literal_eval(acc.split('DICOW_SESSION_RESCORE = ', 1)[1].split('\n"""\n', 1)[0] + '\n"""')
ENV_A = str(OV/'env/dicow-official-torch270/bin/python')
CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1] + '/tools')
import publish_protocol_audit as p
commit = json.loads(open(sys.argv[1] + '/locks/sources.json').read())['ts-asr']['commit']
r = p.dicow_official_evidence(sys.argv[2], commit)
print(json.dumps(dict(problems=r['problems'], a=r.get('a'), b=r.get('b'), eight_a=r.get('eight_a'), eight_b=r.get('eight_b'))))
"""


def evidence(run=RUN):
    d = subprocess.run(['nice', '-n', '10', sys.executable, '-c', CHILD, str(P), run], cwd=P, capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    return json.loads(d.stdout.strip().splitlines()[-1]) if d.returncode == 0 else dict(problems=['CRASH ' + d.stderr[-300:]])


def rescore(side='a'):
    t = jload(rec('T', side))
    d = subprocess.run(['nice', '-n', '10', ENV_A, '-I', '-c', RESCORE, t['official_all_session_wer']], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    got = json.loads(d.stdout.strip().splitlines()[-1]) if d.returncode == 0 and d.stdout.strip() else {}
    return (got.get('sessions') == len(t['sessions']) and got.get('n_differing') == 0
            and [got.get('errors'), got.get('length')] == [t['tcp_errors'], t['tcp_length']]), got


def session_rescore(side='a'):
    L = jload(rec('L', side))
    if not (L.get('needed') and L.get('identical_to_single_process') is not True):
        return True, None
    d = subprocess.run(['nice', '-n', '10', ENV_A, '-I', '-c', SESSION, str(L.get('rescore_folder'))], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    counts = json.loads(d.stdout.strip().splitlines()[-1]) if d.returncode == 0 and d.stdout.strip() else None
    return counts == L.get('session_eight_process'), counts


def mini_rescore(side='a'):
    """acceptance_test.py (v5) 'dicow: re-score of the launcher mini decode': the mini decode's own files of the target session
    re-scored with DICOW_SESSION_RESCORE must equal that session's row of the mini decode's own all_session_wer.csv"""
    L = jload(rec('L', side))
    if not L.get('needed'):
        return True, None
    session = L['batch_items'][0].split(':')[0]
    mini_dir = next((Path(L['attempt'])/'decode').rglob(f'wer/{session}'), None)
    mini_table = next((Path(L['attempt'])/'decode').rglob('all_session_wer.csv'), None)
    if not mini_dir or not mini_table:
        return False, None
    d = subprocess.run(['nice', '-n', '10', ENV_A, '-I', '-c', SESSION, str(mini_dir)], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    counts = json.loads(d.stdout.strip().splitlines()[-1]) if d.returncode == 0 and d.stdout.strip() else None
    row = next((x for x in csv.DictReader(mini_table.open()) if x['session_id'] == session), None)
    return bool(row) and counts == [int(float(row['tcp_errors'])), int(float(row['tcp_length']))], counts


def lat(side='a'):
    return Path(jload(rec('L', side))['attempt'])


def mini_hyp(side='a'):
    return next((lat(side)/'decode').rglob('wer/sdm_TS3003d'))/'tcp_wer_hyp.json'


def rf(side='a'):
    return Path(jload(rec('L', side))['rescore_folder'])


def target(side='a'):
    return jload(rec('L', side))['batch_items'][0].split(':')[1]


def edit_json(path, change):
    d = jload(path)
    d = change(d) or d
    inside(path).write_text(json.dumps(d))


def strip_metrics(log):
    inside(log).write_text(''.join(l for l in Path(log).read_text(errors='replace').splitlines(True) if 'Metrics {' not in l))


def meeteval_counts(folder):
    prog = ("import meeteval,json,sys; r=meeteval.io.load(sys.argv[1]); h=meeteval.io.load(sys.argv[2]);"
            "(_,x),=meeteval.wer.tcpwer(reference=r,hypothesis=h,collar=5).items(); print(json.dumps([x.errors,x.length]))")
    return json.loads(subprocess.check_output([ENV_A, '-I', '-c', prog, str(folder/'ref.json'), str(folder/'tcp_wer_hyp.json')], text=True,
                                              env=dict(os.environ, CUDA_VISIBLE_DEVICES='')))


def coordinated_mini_forgery(side='a'):
    """drop the first target-speaker segment from BOTH the mini decode's hypothesis and the re-score folder's, re-score the session
    with meeteval and write the counts and the 8-process value into the launcher record (only the mini log's Metrics line, which v4
    checks for presence only, still reflects the real decode)"""
    spk = target(side)
    for p in (mini_hyp(side), rf(side)/'tcp_wer_hyp.json'):
        segs = json.loads(p.read_bytes())
        i = next(k for k, s in enumerate(segs) if s['speaker'] == spk)
        inside(p).write_text(json.dumps(segs[:i] + segs[i+1:]))
    counts = meeteval_counts(rf(side))
    L = jload(rec('L', side))
    t = jload(rec('T', side))
    sessions = {k: list(v) for k, v in t['sessions'].items()}
    sessions['sdm_TS3003d'] = counts
    e, n = sum(v[0] for v in sessions.values()), sum(v[1] for v in sessions.values())
    L.update(session_eight_process=counts, tcpWER_percent_eight_process=100*e/n)
    jsave(rec('L', side), L)
    return counts


def l04_record_only(side='a'):
    L = jload(rec('L', side))
    t = jload(rec('T', side))
    se = [L['session_eight_process'][0] + 5, L['session_eight_process'][1]]
    sessions = {k: list(v) for k, v in t['sessions'].items()}
    sessions['sdm_TS3003d'] = se
    L.update(session_eight_process=se, tcpWER_percent_eight_process=100*sum(v[0] for v in sessions.values())/sum(v[1] for v in sessions.values()))
    jsave(rec('L', side), L)


def table(side):
    return Path(jload(rec('T', side))['official_all_session_wer'])


def whole_forgery_with_launcher(side='a'):
    """O03b on AMI SDM DiariZen: one whole-decode hypothesis segment of session sdm_EN2002b removed, the csv and every record total
    recomputed (decode.log's Metrics line is left as the decode wrote it)"""
    s = 'sdm_EN2002b'
    w = table(side).parent/'wer'/s
    segs = json.loads((w/'tcp_wer_hyp.json').read_bytes())
    k = next(i for i, x in enumerate(segs) if len(x['words'].split()) >= 5)  # a segment whose removal changes the errors
    inside(w/'tcp_wer_hyp.json').write_text(json.dumps(segs[:k] + segs[k+1:]))
    e, n = meeteval_counts(w)
    rows = list(csv.DictReader(table(side).open()))
    old = next(int(float(r['tcp_errors'])) for r in rows if r['session_id'] == s)
    for r in rows:
        if r['session_id'] == s:
            r['tcp_errors'] = str(float(e))
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    inside(table(side)).write_text(buf.getvalue())
    d = e - old
    t = jload(rec('T', side))
    t['sessions'][s][0] += d
    t['tcp_errors'] += d
    t['per_session_sums'][0] += d
    wer = t['tcp_errors']/t['tcp_length']
    t['official_metrics'] = {k: (wer if k.endswith('_tcp_wer') else t['tcp_errors'] if k.endswith('_tcp_errors') else v) for k, v in t['official_metrics'].items()}
    t['tcpWER_percent'] = 100*wer
    jsave(rec('T', side), t, sort=True)
    r = jload(rec('R', side))
    r.update(tcp_errors=t['tcp_errors'], tcpWER_percent=t['tcpWER_percent'])
    jsave(rec('R', side), r)
    reseal(side)
    L = jload(rec('L', side))
    sessions = {k: list(v) for k, v in t['sessions'].items()}
    sessions['sdm_TS3003d'] = L['session_eight_process']
    L.update(tcpWER_percent_single_process=t['tcpWER_percent'],
             tcpWER_percent_eight_process=100*sum(v[0] for v in sessions.values())/sum(v[1] for v in sessions.values()))
    jsave(rec('L', side), L)
    return t['tcpWER_percent']


def log_only_command(side='a'):
    log = Path(jload(rec('T', side))['official_log'])
    inside(log).write_text(log.read_text().split('\n', 1)[0] + '\n')


def b_attempt_hardlinks():
    """installation b's decode attempt made of hard links to installation a's files (content identical, A = B), except its own
    command.json and decode.log"""
    a_att, b_att = Path(jload(rec('T', 'a'))['official_attempt']), Path(jload(rec('T', 'b'))['official_attempt'])
    n = 0
    for p in a_att.rglob('*'):
        if p.is_file() and p.name not in ('command.json', 'decode.log'):
            q = b_att/p.relative_to(a_att)
            if q.is_file() and q.read_bytes() == p.read_bytes() and not q.samefile(p):
                inside(q).unlink()
                os.link(inside(p), q)
                n += 1
    return n


def b_env_symlink_to_a():
    q = OV/'env/dicow-official-torch270-b'
    inside(q.parent)
    q.unlink()
    os.symlink(f'{REAL}/env/dicow-official-torch270', q)


def b_tree_hardlinks():
    """tree a and tree b replaced (in the overlay) by a sandbox copy of tree a and a hard-link copy of that copy"""
    store = inside(P/'.tree-store')
    if store.exists():
        shutil.rmtree(store)
    store.mkdir()
    subprocess.run(['cp', '-a', f'{REAL}/src/{TREE_A}', str(store/'a')], check=True)
    subprocess.run(['cp', '-al', str(store/'a'), str(store/'b')], check=True)
    for name, folder in ((TREE_A, 'a'), (TREE_B, 'b')):
        q = OV/'src'/name
        inside(q.parent)
        q.unlink()
        os.symlink(str(store/folder), q)


def b_tree_copy_no_links():
    """control: tree b = a sandbox byte copy of tree a (other inodes): must stay accepted (separate files, same content)"""
    store = inside(P/'.tree-store')
    if store.exists():
        shutil.rmtree(store)
    store.mkdir()
    subprocess.run(['cp', '-a', f'{REAL}/src/{TREE_A}', str(store/'a')], check=True)
    subprocess.run(['cp', '-a', f'{REAL}/src/{TREE_B}', str(store/'b')], check=True)
    for name, folder in ((TREE_A, 'a'), (TREE_B, 'b')):
        q = OV/'src'/name
        q.unlink()
        os.symlink(str(store/folder), q)


cases = [
    ('B00 relocated copies, unchanged (baseline)', 'accept', lambda: None),
    ('F01 launcher mini decode log without its Metrics line', 'reject', lambda: strip_metrics(lat('a')/'decode.log')),
    ('F02 mini decode target-speaker hypothesis edited (re-score folder untouched)', 'reject',
     lambda: edit_json(mini_hyp('a'), lambda segs: [dict(s, words=s['words'] + ' extra') if s['speaker'] == target('a') else s for s in segs])),
    ('F03 re-score hypothesis with a non-target speaker segment changed', 'reject',
     lambda: edit_json(rf('a')/'tcp_wer_hyp.json', lambda segs: [dict(s, words='changed') if (s['speaker'] != target('a') and i == 0) else s
                                                                  for i, s in enumerate(segs)])),
    ('F04 re-score ref.json not byte-equal (one space appended)', 'reject', lambda: inside(rf('a')/'ref.json').write_bytes((rf('a')/'ref.json').read_bytes() + b' ')),
    ('F05 session_eight_process and 8-process value changed consistently in the record (L04): acceptance session re-score', 'reject', l04_record_only),
    ('F06 coordinated forgery of the mini decode and re-score hypotheses, record counts recomputed', 'reject', coordinated_mini_forgery),
    ('F07 O06: whole decode log holds only the COMMAND line', 'reject', log_only_command),
    ('F08 O03b: whole-decode hypothesis, csv and records forged consistently, launcher values updated', 'reject', whole_forgery_with_launcher),
    ('M01 installation b decode attempt made of hard links to a\'s files', 'reject', b_attempt_hardlinks),
    ('M02 installation b environment is a symlink to installation a\'s', 'reject', b_env_symlink_to_a),
    ('M03 trees a and b are hard links of one copy', 'reject', b_tree_hardlinks),
    ('M04 control: trees a and b as separate sandbox byte copies (other inodes)', 'accept', b_tree_copy_no_links),
]

build()
if not (OV/'.relocated').exists():
    relocate()
    (OV/'.relocated').write_text('records and copies relocated to the overlay\n')
results = []
only = sys.argv[3:]
for name, want, mutate in cases:
    if only and not any(name.startswith(o) for o in only):
        continue
    snapshot()
    info = None
    try:
        info = mutate()
        ev = evidence()
        ok_rs, got_rs = rescore('a')
        ok_ss, got_ss = session_rescore('a')
        ok_ms, got_ms = mini_rescore('a')
    finally:
        restore()
    got_ev = 'reject' if ev['problems'] else 'accept'
    combined = 'reject' if (ev['problems'] or not ok_rs or not ok_ss or not ok_ms) else 'accept'
    item = dict(case=name, expected=want, evidence=got_ev, rescore_ok=ok_rs, session_rescore_ok=ok_ss, acceptance_combined=combined,
                behaves=combined == want, problems=ev['problems'][:3], values=[ev.get('a'), ev.get('b'), ev.get('eight_a'), ev.get('eight_b')],
                session_rescore=got_ss, mini_rescore_ok=ok_ms, mini_rescore=got_ms, info=info)
    results.append(item)
    print(('ok  ' if item['behaves'] else 'GAP ') + name, '| evidence', got_ev, '| rescore', ok_rs, '| session', ok_ss, '| mini', ok_ms, '| combined', combined,
          ev['problems'][:1], flush=True)
OUT.write_text(json.dumps(dict(sandbox=str(P), overlay=str(OV), cases=results, behaving=sum(r['behaves'] for r in results), total=len(results)),
                          indent=1, default=str) + '\n')
print(sum(r['behaves'] for r in results), '/', len(results))
