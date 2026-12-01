"""Re-audit: recompute each condition's tcpWER (collar 5) from the stored per-session ref.json / tcp_wer_hyp.json of the
official attempt, with meeteval called directly (not through the release's calc_wer or its csv), and check provenance of
those files (inside the official attempt, written during the official process's own run window, no inode shared with the
modified-tree production folder).  Read-only; prints JSON to stdout.

    CUDA_VISIBLE_DEVICES= .artifacts/env/dicow-official-torch270/bin/python -I audit/reaudit-dicow/scripts/q1_rescore.py RUN INST
"""
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

import meeteval

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = (base/'.artifacts').resolve()
run, inst = sys.argv[1], sys.argv[2]
rec = json.loads((base/'evidence/inputs'/f'dicow-official-tree-condition-{inst}-{run}.json').read_bytes())
table = Path(rec['official_all_session_wer'])
wer_dir = table.parent/'wer'
start, end = rec['started_unix'], rec['finished_unix']
rows = {r['session_id']: r for r in csv.DictReader(table.open())}
tot_e = tot_l = 0
diff = []
outside_window = []
prod_inodes = set()
prod = root/'outputs'/run
for p in prod.glob('group-*/attempt-*/decode/**/wer/*/*.json'):
    st = p.stat()
    prod_inodes.add((st.st_dev, st.st_ino))
shared = 0
for s in sorted(p.name for p in wer_dir.iterdir()):
    ref_p, hyp_p = wer_dir/s/'ref.json', wer_dir/s/'tcp_wer_hyp.json'
    for p in (ref_p, hyp_p):
        st = p.stat()
        if not (start <= st.st_mtime <= end):
            outside_window.append(str(p))
        shared += (st.st_dev, st.st_ino) in prod_inodes
    ref = meeteval.io.load(ref_p)
    hyp = meeteval.io.load(hyp_p)
    if len(hyp) == 0:  # what the release's calc_wer does for an empty hypothesis (utils/general.create_dummy_seg_list)
        hyp = meeteval.io.SegLST([{'session_id': s, 'start_time': Decimal(0), 'end_time': Decimal(0), 'speaker': '', 'words': ''}])
    res = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=5)
    (sid, r), = res.items()
    tot_e += r.errors
    tot_l += r.length
    row = rows[s]
    if (r.errors, r.length) != (int(float(row['tcp_errors'])), int(float(row['tcp_length']))):
        diff.append((s, r.errors, r.length, row['tcp_errors'], row['tcp_length']))
print(json.dumps(dict(run=run, installation=inst, sessions=len(rows), recomputed_errors=tot_e, recomputed_length=tot_l,
                      recomputed_tcpWER_percent=100*tot_e/tot_l, record_tcp_errors=rec['tcp_errors'], record_tcp_length=rec['tcp_length'],
                      record_tcpWER_percent=rec['tcpWER_percent'], equal=(tot_e, tot_l) == (rec['tcp_errors'], rec['tcp_length']),
                      sessions_differing_from_csv=diff[:10], n_sessions_differing=len(diff),
                      files_written_outside_official_run_window=len(outside_window), example_outside=outside_window[:3],
                      files_sharing_inode_with_modified_tree_folder=shared, meeteval=meeteval.__version__ if hasattr(meeteval, '__version__') else None)))
