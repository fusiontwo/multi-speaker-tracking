import hashlib, json, os, sys
from pathlib import Path
sys.argv = [sys.argv[0]]
exec(open(sys.argv[0].replace('verify_dixtral_runtime.py', 'verify_disk_copies.py')).read().split('out = {}')[0])
for name in ('dixtral-torch210-1000', 'dixtral-torch210-1000-independent'):
    r = rec[name]; inv = inventory(r['disk'])
    text = (Path(r['disk'])/'runtime.json').read_text()
    old = text.replace('/home/yereum/speech-official-XyMSS1/staging/shm-relocated/', '/dev/shm/')
    inv['runtime.json'] = ('file', len(old.encode()), hashlib.sha256(old.encode()).hexdigest())
    h = hashlib.sha256(json.dumps(sorted(inv.items())).encode()).hexdigest()
    print(name, 'all entries except runtime.json python path identical to the relocation record:', h == r['sha256_of_inventory'])
