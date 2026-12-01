"""Re-audit phase 2a binding: digest (relative path + sha256 of every file, sorted) of the AMI IHM-mix oracle official attempts and
its launcher attempts. Read-only. Re-check: python3 audit/reaudit-dicow/scripts/p2a_bind_outputs.py --check"""
import hashlib, json, sys
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
out_p = base/'audit/reaudit-dicow/out/phase2a/p2a_bind_outputs.json'
run = 'dicow-ami-ihm-oracle-ctc-native'
folders = []
for inst in 'ab':
    folders.append(Path(json.loads((base/'evidence/inputs'/f'dicow-official-tree-condition-{inst}-{run}.json').read_bytes())['official_attempt']))
    folders.append(Path(json.loads((base/'evidence/inputs'/f"dicow-launcher-batch{'-b' if inst == 'b' else ''}-{run}.json").read_bytes())['attempt']))
res = {}
for f in folders:
    h, n = hashlib.sha256(), 0
    for p in sorted(x for x in f.rglob('*') if x.is_file()):
        h.update(str(p.relative_to(f)).encode() + b'\0' + hashlib.sha256(p.read_bytes()).hexdigest().encode() + b'\n'); n += 1
    res[str(f)] = dict(files=n, digest=h.hexdigest())
res['records_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((base/'evidence/inputs').glob(f'*{run}*.json'))}
if '--check' in sys.argv:
    old = json.loads(out_p.read_bytes())
    print({k: ('same' if old.get(k) == v else 'CHANGED') for k, v in res.items()})
else:
    out_p.write_text(json.dumps(res, indent=1) + '\n'); print(json.dumps(res, indent=1)[:1500])
