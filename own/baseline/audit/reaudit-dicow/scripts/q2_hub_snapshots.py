"""Re-audit: the hub snapshots the segment driver loaded (diarizen s80-md, pyannote wespeaker embedding) equal locks/hub.json. Read-only."""
import hashlib, json
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
hub = (base/'.artifacts/hub').resolve()
lock = json.loads((base/'locks/hub.json').read_bytes())
res = {}
for key, info in lock.items():
    if not isinstance(info, dict) or 'id' not in info or info['id'] not in ('BUT-FIT/diarizen-wavlm-large-s80-md', 'pyannote/wespeaker-voxceleb-resnet34-LM'):
        continue
    folder = hub/('models--' + info['id'].replace('/', '--'))
    ref = (folder/'refs/main').read_text().strip() if (folder/'refs/main').is_file() else None
    snap = folder/'snapshots'/info['revision']
    bad = []
    for name, f in info['files'].items():
        p = snap/name
        if not p.is_file():
            bad.append((name, 'missing')); continue
        data = p.read_bytes()
        if 'sha256' in f:
            ok = hashlib.sha256(data).hexdigest() == f['sha256']
        else:
            ok = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() == f['blob']
        if not ok:
            bad.append(name)
    res[key] = dict(id=info['id'], lock_revision=info['revision'], refs_main=ref, snapshots=sorted(p.name for p in (folder/'snapshots').iterdir()),
                    files=len(info['files']), mismatched=bad)
(base/'audit/reaudit-dicow/out/q2_hub_snapshots.json').write_text(json.dumps(res, indent=1)+'\n')
print(json.dumps(res, indent=1))
