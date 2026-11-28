#!/usr/bin/env python3
"""Score stored DiCoW tcp_wer_hyp.json files against the AUTHORS' published EMMA references (HF Space
BUT-FIT/EMMA_leaderboard @ 8a0516cc), normalised with the official whisper_nsf normaliser from the pristine tree.
Independent of the repository's ref.json. Usage: score_vs_emma.py EMMA_JSON SESSION_PREFIX_MAP RUN_FOLDER..."""
import json, sys, collections
from decimal import Decimal
from pathlib import Path
sys.path.insert(0, '/home/yereum/speech-official-XyMSS1/src/ts-asr-pristine-4f100c039dd1/src')
from txt_norm import get_text_norm
import meeteval
tn = get_text_norm('whisper_nsf')
emma = json.load(open(sys.argv[1]))
mode = sys.argv[2]   # how to map EMMA session id -> run session id
def map_id(s):
    if mode == 'ami-sdm': return 'sdm_' + s if not s.startswith('sdm_') else s
    if mode == 'ami-ihm': return s
    if mode.startswith('lsmix'):
        return s.split('-', 3)[-1] if s.count('test-clean') == 2 else s
    raise ValueError(mode)
by = collections.defaultdict(list)
for seg in emma:
    sid = map_id(seg['session_id'])
    w = tn(seg['words'])
    by[sid].append(dict(session_id=sid, start_time=Decimal(str(seg['start_time'])), end_time=Decimal(str(seg['end_time'])),
                        speaker=seg['speaker'], words=w))
res = {}
for folder in map(Path, sys.argv[3:]):
    hyps = {}
    for receipt in folder.glob('group-*/attempt-*/completed.json'):
        report = receipt.parent/json.loads(receipt.read_bytes())['report']
        for d in (report.parent/'wer').iterdir():
            hyps[d.name] = d/'tcp_wer_hyp.json'
    missing = sorted(set(by) - set(hyps)); extra = sorted(set(hyps) - set(by))
    E = L = 0
    for sid in sorted(set(by) & set(hyps)):
        ref = meeteval.io.SegLST(by[sid])
        hyp = meeteval.io.load(hyps[sid])
        if len(hyp) == 0:
            hyp = meeteval.io.SegLST([{'session_id': sid, 'start_time': Decimal(0), 'end_time': Decimal(0), 'speaker': '', 'words': ''}])
        r, = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=5).values()
        E += r.errors; L += r.length
    res[folder.name] = dict(emma_sessions=len(by), run_sessions=len(hyps), missing_in_run=len(missing), extra_in_run=len(extra),
                            examples_missing=missing[:3], examples_extra=extra[:3], tcp_errors=E, tcp_length=L,
                            tcpWER_percent_vs_emma=100*E/L if L else None)
    print(folder.name, json.dumps(res[folder.name]), flush=True)
