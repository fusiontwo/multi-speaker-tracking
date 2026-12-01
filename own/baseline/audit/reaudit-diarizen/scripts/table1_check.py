"""Test-set statistics against the paper's Table I (arXiv 2506.18623v3 = docs/diarizen.pdf): recordings, speaker range, hours.
Usage: python3 -I table1_check.py <artifacts> <out.json>"""
import json, sys, wave
from collections import defaultdict
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2])
def spk(paths):
    s = defaultdict(set)
    for p in paths:
        for l in Path(p).read_text().splitlines():
            f = l.split()
            if f and f[0] == 'SPEAKER': s[f[1]].add(f[7])
    return {k: len(v) for k, v in s.items()}
dz = root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test'
res = {}
ami = {r['session']: r for r in json.loads((root / 'data/ami/manifest.json').read_text()) if r['channel'] == 'sdm'}
s = spk([dz / 'AMI/rttm']); res['AMI'] = dict(paper=[16, '3-4', 9.1], recs=len(s), spk=[min(s.values()), max(s.values())], hours=round(sum(r['frames'] for r in ami.values()) / 16000 / 3600, 2))
ali = [r for r in json.loads((root / 'data/alimeeting/manifest.json').read_text())['files'] if '/Test_Ali_far/' in r['member']]
s = spk([dz / 'AliMeeting/rttm']); res['AliMeeting'] = dict(paper=[20, '2-4', 10.8], recs=len(s), spk=[min(s.values()), max(s.values())], hours=round(sum(r['frames'] for r in ali) / 16000 / 3600, 2))
ms = json.loads((root / 'data/diarization-benchmarks/msdwild/manifest.json').read_text())
s = spk([root / 'data/diarization-benchmarks/msdwild/rttm']); res['MSDWild few.val'] = dict(paper=[490, '2-4', 9.9], recs=len(s), spk=[min(s.values()), max(s.values())], hours=round(sum(r['frames'] for r in ms) / 16000 / 3600, 2))
vx = json.loads((root / 'data/voxconverse/manifest.json').read_text())
s = spk(sorted((root / 'data/voxconverse/refs').glob('*.rttm'))); res['VoxConverse test'] = dict(paper=[232, '1-21', 43.5], recs=len(s), spk=[min(s.values()), max(s.values())], hours=round(sum(r['frames'] for r in vx) / 16000 / 3600, 2))
ns = json.loads((root / 'data/diarization-benchmarks/nsf/manifest.json').read_text())
s = spk([root / 'data/diarizen-nsf-reference/rttm']); res['NOTSOFAR-1 SC'] = dict(paper=[160, '3-7', 16.7], recs=len(s), spk=[min(s.values()), max(s.values())], hours=round(sum(r['frames'] for r in ns) / 16000 / 3600, 2))
json.dump(res, open(out, 'w'), indent=1)
for k, v in res.items(): print(k, v)
