"""Re-audit phase 2b binding: digest (relative path + sha256 of every file, sorted) of the AMI DiariZen-segment official decode,
driver and launcher attempts that exist, plus the SHA-256 of their records. Read-only.
Re-check: python3 audit/reaudit-dicow/scripts/p2b_bind_outputs.py --check"""
import hashlib, json, sys
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
ev = base/'evidence/inputs'
out_p = base/'audit/reaudit-dicow/out/phase2b2/p2b2_bind_outputs.json'
folders, records = [], {}
for run in ('dicow-ami-sdm-diar-direct-ctc-native', 'dicow-ami-ihm-diar-direct-ctc-native'):
    for inst in 'ab':
        s = '-b' if inst == 'b' else ''
        for name, key in ((f'dicow-official-tree-condition-{inst}-{run}.json', 'official_attempt'), (f'dicow-official-diarizen-driver{s}-{run}.json', 'attempt'),
                          (f'dicow-launcher-batch{s}-{run}.json', 'attempt'), (f'dicow-official-full{s}-{run}.json', None)):
            p = ev/name
            if p.is_file():
                records[name] = hashlib.sha256(p.read_bytes()).hexdigest()
                d = json.loads(p.read_bytes())
                if key and d.get(key):
                    folders.append(Path(d[key]))
res = {'records_sha256': records}
for f in folders:
    h, n = hashlib.sha256(), 0
    for p in sorted(x for x in f.rglob('*') if x.is_file()):
        h.update(str(p.relative_to(f)).encode() + b'\0' + hashlib.sha256(p.read_bytes()).hexdigest().encode() + b'\n'); n += 1
    res[str(f)] = dict(files=n, digest=h.hexdigest())
if '--check' in sys.argv:
    old = json.loads(out_p.read_bytes())
    print({k: ('same' if old.get(k) == v else 'CHANGED/NEW') for k, v in res.items()})
else:
    out_p.write_text(json.dumps(res, indent=1) + '\n'); print(len(folders), 'folders,', len(records), 'records bound')
