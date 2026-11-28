#!/usr/bin/env python3
"""Independent CPU re-scoring of stored DiCoW hypothesis/reference SegLST JSON files with MeetEval tcpWER (collar 5)
and cpWER. Reads only. Compares per-session error counts with each run's all_session_wer.csv and score.json.
Usage: rescore_dicow.py OUT.json RUN_FOLDER [RUN_FOLDER ...]"""
import csv, json, sys, time
from decimal import Decimal
from pathlib import Path
import meeteval

out_json = Path(sys.argv[1])
results = {}
for folder in map(Path, sys.argv[2:]):
    t0 = time.time()
    tot = dict(tcp_errors=0, tcp_length=0, cp_errors=0, cp_length=0)
    mism = []
    nsess = 0
    empty_hyp = 0
    claimed_rows = {}
    for receipt in sorted(folder.glob('group-*/attempt-*/completed.json')):
        attempt = receipt.parent
        report = attempt/json.loads(receipt.read_bytes())['report']
        with report.open() as f:
            for row in csv.DictReader(f):
                claimed_rows[row['session_id']] = row
        for sdir in sorted((report.parent/'wer').iterdir()):
            sid = sdir.name
            ref = meeteval.io.load(sdir/'ref.json')
            hyp = meeteval.io.load(sdir/'tcp_wer_hyp.json')
            if len(hyp) == 0:
                empty_hyp += 1
                hyp = meeteval.io.SegLST([{'session_id': ref.segments[0]['session_id'], 'start_time': Decimal(0),
                                           'end_time': Decimal(0), 'speaker': '', 'words': ''}])
            tcp = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=5)
            cp = meeteval.wer.cpwer(reference=ref, hypothesis=hyp)
            (k1, v1), = tcp.items(); (k2, v2), = cp.items()
            nsess += 1
            tot['tcp_errors'] += v1.errors; tot['tcp_length'] += v1.length
            tot['cp_errors'] += v2.errors; tot['cp_length'] += v2.length
            c = claimed_rows.get(sid)
            if c is None or int(float(c['tcp_errors'])) != v1.errors or int(float(c['tcp_length'])) != v1.length \
                    or int(float(c['cp_errors'])) != v2.errors or int(float(c['cp_length'])) != v2.length:
                mism.append(dict(session=sid, mine=(v1.errors, v1.length, v2.errors, v2.length),
                                 claimed=None if c is None else (c['tcp_errors'], c['tcp_length'], c['cp_errors'], c['cp_length'])))
    score = json.loads((folder/'score.json').read_bytes())
    combined = {}
    with (folder/'all_session_wer.csv').open() as f:
        for row in csv.DictReader(f):
            combined[row['session_id']] = row
    results[folder.name] = dict(sessions_rescored=nsess, sessions_in_combined_csv=len(combined), empty_hypotheses=empty_hyp,
                                **tot, tcpWER_percent_rescored=100*tot['tcp_errors']/tot['tcp_length'],
                                cpWER_percent_rescored=100*tot['cp_errors']/tot['cp_length'],
                                tcpWER_percent_claimed_score_json=score['tcpWER_percent'], recordings_claimed=score['recordings'],
                                per_session_mismatches=len(mism), first_mismatches=mism[:5], seconds=round(time.time()-t0, 1))
    print(folder.name, json.dumps({k: v for k, v in results[folder.name].items() if k != 'first_mismatches'}), flush=True)
    out_json.write_text(json.dumps(results, indent=1, default=str))
