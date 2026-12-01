"""Re-score stored DiCoW / Dixtral hypotheses with MeetEval (the release scorer) from the per-session ref/hyp JSON files of
every completed attempt, and compare the corpus rate with the run's score.json.  Read-only; prints JSON lines.

    <env python> meeteval_rescore.py tcp|cp RUN_FOLDER [RUN_FOLDER ...]
"""
import json
import sys
from pathlib import Path

import meeteval

metric = sys.argv[1]
for run in map(Path, sys.argv[2:]):
    receipts = sorted(run.glob('group-*/attempt-*/completed.json'))
    errors = length = sessions = 0
    seen = set()
    for receipt in receipts:
        part = receipt.parent
        csvs = list((part/'decode').rglob('all_session_wer.csv'))
        assert len(csvs) == 1, (part, csvs)
        wer_dir = csvs[0].parent/'wer'
        for sess in sorted(p for p in wer_dir.iterdir() if p.is_dir()):
            ref = meeteval.io.load(sess/'ref.json')
            hyp_file = sess/'tcp_wer_hyp.json'
            hyp = meeteval.io.load(hyp_file)
            if len(hyp) == 0:
                hyp = meeteval.io.SegLST([dict(session_id=sess.name, start_time=0., end_time=0., words='', speaker='dummy')])
            if metric == 'tcp':
                res = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=5)
            else:
                res = meeteval.wer.cpwer(reference=ref, hypothesis=hyp)
            for sid, r in res.items():
                assert sid not in seen, sid
                seen.add(sid)
                errors += r.errors
                length += r.length
                sessions += 1
    score = json.loads((run/'score.json').read_bytes())
    stored = score.get('tcpWER_percent' if metric == 'tcp' else 'cpWER_percent')
    print(json.dumps(dict(run=run.name, receipts=len(receipts), sessions=sessions, errors=errors, length=length,
                          rescored_percent=100*errors/length, stored_percent=stored,
                          difference=None if stored is None else 100*errors/length - stored)), flush=True)
