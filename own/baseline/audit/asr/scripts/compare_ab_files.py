#!/usr/bin/env python3
"""Compare A and B DiCoW per-session hypothesis/reference files: byte equality, inode sharing, per-group source."""
import json, sys, os, hashlib, collections
from pathlib import Path
out = Path('/home/yereum/speech-official-XyMSS1/outputs')

def sessions(folder):
    res = {}
    for receipt in sorted(folder.glob('group-*/attempt-*/completed.json')):
        a = receipt.parent
        rt = json.loads((a/'decode/runtime.json').read_bytes())
        src = rt.get('source', 'NONE(legacy ts-asr)').split('/')[-1]
        reused = (a/'reused-group.json').exists()
        report = a/json.loads(receipt.read_bytes())['report']
        for d in (report.parent/'wer').iterdir():
            res[d.name] = dict(dir=d, source=src, reused=reused, group=a.parent.name)
    return res

def cmp(fa, fb):
    sa, sb = sessions(fa), sessions(fb)
    assert set(sa) == set(sb), (len(sa), len(sb))
    stats = collections.Counter()
    pairs = collections.Counter()
    diffs = []
    shared_inodes = 0
    for s in sa:
        for name in ('tcp_wer_hyp.json', 'ref.json'):
            pa, pb = sa[s]['dir']/name, sb[s]['dir']/name
            if os.stat(pa).st_ino == os.stat(pb).st_ino:
                shared_inodes += 1
            same = pa.read_bytes() == pb.read_bytes()
            stats[(name, same)] += 1
            if name == 'tcp_wer_hyp.json':
                pairs[(sa[s]['source'], sb[s]['source'], same)] += 1
                if not same:
                    diffs.append(s)
    return dict(A=str(fa.name), B=str(fb.name), sessions=len(sa), shared_inodes=shared_inodes,
                equal_counts={f'{k[0]}:{k[1]}': v for k, v in stats.items()},
                source_pairs={f'{k[0]}|{k[1]}|identical={k[2]}': v for k, v in pairs.items()}, differing_sessions=diffs[:20])

res = []
for s in sys.argv[1:]:
    for kind, A, B in [('oracle', f'dicow-{s}-oracle-ctc-native', f'dicow-independent-{s}-oracle-native'),
                       ('diar', f'dicow-{s}-diar-direct-ctc-native', f'dicow-independent-{s}-diar-direct-native')]:
        r = cmp(out/A, out/B); r['condition'] = f'{s}:{kind}'; res.append(r)
        print(json.dumps(r))
