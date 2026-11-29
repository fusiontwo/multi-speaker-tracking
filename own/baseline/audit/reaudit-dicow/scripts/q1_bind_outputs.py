"""Re-audit binding: one digest per official decode attempt and driver attempt over every file in it (relative path + sha256,
sorted), so a later phase can detect any change to the stored per-session files the records do not hash individually.
Read-only.  Re-run and compare: python3 audit/reaudit-dicow/scripts/q1_bind_outputs.py --check"""
import hashlib, json, sys
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
out_p = base/'audit/reaudit-dicow/out/q1_bind_outputs.json'
RUNS = ['dicow-lsmix-1-oracle-ctc-native', 'dicow-lsmix-1-diar-direct-ctc-native', 'dicow-lsmix-2-oracle-ctc-native',
        'dicow-lsmix-2-diar-direct-ctc-native', 'dicow-ami-sdm-oracle-ctc-native']
folders = []
for run in RUNS:
    for inst in 'ab':
        rec = json.loads((base/'evidence/inputs'/f'dicow-official-tree-condition-{inst}-{run}.json').read_bytes())
        folders.append(Path(rec['official_attempt']))
        if '-diar' in run:
            drv = json.loads((base/'evidence/inputs'/f"dicow-official-diarizen-driver{'-b' if inst == 'b' else ''}-{run}.json").read_bytes())
            folders.append(Path(drv['attempt']))
res = {}
for f in folders:
    h = hashlib.sha256()
    n = 0
    for p in sorted(x for x in f.rglob('*') if x.is_file()):
        h.update(str(p.relative_to(f)).encode() + b'\0' + hashlib.sha256(p.read_bytes()).hexdigest().encode() + b'\n')
        n += 1
    res[str(f)] = dict(files=n, digest=h.hexdigest())
if '--check' in sys.argv:
    old = json.loads(out_p.read_bytes())
    print({k: ('same' if old.get(k) == v else f'CHANGED {old.get(k)} -> {v}') for k, v in res.items()})
else:
    out_p.write_text(json.dumps(res, indent=1)+'\n')
    print(json.dumps(res, indent=1))
