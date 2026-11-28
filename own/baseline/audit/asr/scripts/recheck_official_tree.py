#!/usr/bin/env python3
"""Re-compare each dicow-official-tree-torch270-* attempt with the production group it names (bytes, inodes, counts)."""
import csv, json, os, sys
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline'); root = Path('/home/yereum/speech-official-XyMSS1')
for ev in sorted((base/'evidence/inputs').glob('dicow-official-tree-torch270-*.json')):
    e = json.loads(ev.read_bytes())
    att = root/'outputs'/f"dicow-official-tree-{e['name']}"/(e.get('reused_attempt') or 'attempt-001')
    cmd = json.loads((att/'command.json').read_bytes())
    prod, = [p.parent for p in (root/'outputs'/e['production_run']/e['group']).glob('attempt-*/completed.json')]
    off_csv, = (att/'decode').rglob('all_session_wer.csv'); prod_csv, = (prod/'decode').rglob('all_session_wer.csv')
    a = {r['session_id']: r for r in csv.DictReader(open(off_csv))}; b = {r['session_id']: r for r in csv.DictReader(open(prod_csv))}
    same = n = shared = 0
    for s in a:
        for name in ('tcp_wer_hyp.json', 'ref.json'):
            x, y = off_csv.parent/'wer'/s/name, prod_csv.parent/'wer'/s/name
            n += 1; same += x.read_bytes() == y.read_bytes(); shared += os.stat(x).st_ino == os.stat(y).st_ino
    err = (sum(int(float(r['tcp_errors'])) for r in a.values()), sum(int(float(b[s]['tcp_errors'])) for s in a))
    prod_rt = json.loads((prod/'decode/runtime.json').read_bytes())
    log = (att/'decode.log').read_text(errors='replace')
    print(json.dumps(dict(check=e['name'], official_python=cmd[0].split('/')[-3], official_script=cmd[1].split('/')[-3],
        official_log_torch=('2.7.0+cu128' in log), sessions=len(a), production_sessions_in_group=len(b), files_identical=[same, n], shared_inodes=shared,
        tcp_errors_official_vs_production=err, production_source=prod_rt.get('source', 'NONE (legacy ts-asr)').split('/')[-1],
        production_python=prod_rt['python'].split('/')[-3])))
