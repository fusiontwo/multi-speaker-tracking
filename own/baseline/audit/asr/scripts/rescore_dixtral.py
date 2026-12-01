#!/usr/bin/env python3
"""Independent CPU re-scoring of stored Dixtral hypothesis/reference SegLST files with MeetEval cpWER; A/B comparison."""
import csv, json, os, sys, time, collections
from decimal import Decimal
from pathlib import Path
import meeteval
out = Path('/home/yereum/speech-official-XyMSS1/outputs')
res = {}
def sessions(folder):
    score = json.loads((folder/'score.json').read_bytes())
    s = {}
    meta = dict(pythons=collections.Counter(), torch=collections.Counter(), source_modified=collections.Counter(), first=None, last=None, groups=len(score['groups']))
    for g in score['groups']:
        a = folder/g['attempt']
        rt = json.loads((a/'runtime.json').read_bytes())
        meta['pythons'][rt['python']] += 1; meta['torch'][rt['packages']['torch']] += 1; meta['source_modified'][rt['source_modified']] += 1
        csvp, = list((a/'decode').rglob('all_session_wer.csv'))
        rows = {r['session_id']: r for r in csv.DictReader(open(csvp))}
        for sid, r in rows.items():
            d = csvp.parent/'wer'/sid
            s[sid] = dict(dir=d, row=r)
            m = (d/'tcp_wer_hyp.json').stat().st_mtime
            meta['first'] = m if meta['first'] is None else min(meta['first'], m)
            meta['last'] = m if meta['last'] is None else max(meta['last'], m)
    for k in ('first', 'last'):
        meta[k] = time.strftime('%m-%d %H:%M', time.localtime(meta[k]))
    meta = {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in meta.items()}
    return score, s, meta
for key in sys.argv[1:]:
    A, B = out/f'dixtral-asr-torch210-{key}-primary', out/f'dixtral-asr-torch210-{key}-independent'
    sa_score, sa, ma = sessions(A); sb_score, sb, mb = sessions(B)
    assert set(sa) == set(sb)
    E = L = 0; mism = 0; same = 0; shared = 0; empty = 0
    for sid in sa:
        ref = meeteval.io.load(sa[sid]['dir']/'ref.json'); hyp = meeteval.io.load(sa[sid]['dir']/'tcp_wer_hyp.json')
        if len(hyp) == 0:
            empty += 1
            hyp = meeteval.io.SegLST([{'session_id': ref.segments[0]['session_id'], 'start_time': Decimal(0), 'end_time': Decimal(0), 'speaker': '', 'words': ''}])
        r, = meeteval.wer.cpwer(reference=ref, hypothesis=hyp).values()
        E += r.errors; L += r.length
        for side in (sa, sb):
            if int(side[sid]['row']['cp_errors']) != r.errors or int(side[sid]['row']['cp_length']) != r.length:
                mism += 1
        for name in ('tcp_wer_hyp.json', 'ref.json'):
            pa, pb = sa[sid]['dir']/name, sb[sid]['dir']/name
            same += pa.read_bytes() == pb.read_bytes()
            shared += os.stat(pa).st_ino == os.stat(pb).st_ino
    res[key] = dict(sessions=len(sa), empty_hyp=empty, cp_errors=E, cp_length=L, cpWER_rescored=100*E/L,
                    A_score_json=sa_score['cpWER_percent'], B_score_json=sb_score['cpWER_percent'],
                    per_session_count_mismatches=mism, AB_byte_identical_files=[same, 2*len(sa)], AB_shared_inodes=shared, A_meta=ma, B_meta=mb)
    print(key, json.dumps(res[key]), flush=True)
Path('/home/yereum/proj/multi-speaker/own/baseline/audit/asr/out/rescore_dixtral.json').write_text(json.dumps(res, indent=1))
