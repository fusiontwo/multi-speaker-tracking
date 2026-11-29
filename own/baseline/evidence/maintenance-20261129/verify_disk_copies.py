import hashlib, json, os, sys
from pathlib import Path
rec = json.load(open('/home/yereum/speech-official-XyMSS1/staging/shm-relocated/RELOCATED.json'))
def inventory(top):  # same as tools/relocate_shm.py inventory()
    entries = {}
    for directory, folders, files in os.walk(top, followlinks=False):
        base = Path(directory)
        for name in folders + files:
            path = base/name
            key = str(path.relative_to(top))
            if path.is_symlink():
                entries[key] = ('link', os.readlink(path))
            elif path.is_dir():
                entries[key] = ('dir', None)
            else:
                with path.open('rb') as stream:
                    entries[key] = ('file', path.stat().st_size, hashlib.file_digest(stream, 'sha256').hexdigest())
    return entries
out = {}
for name in sys.argv[1:]:
    r = rec[name]; inv = inventory(r['disk'])
    h = hashlib.sha256(json.dumps(sorted(inv.items())).encode()).hexdigest()
    out[name] = dict(disk=r['disk'], recorded_entries=r['entries'], entries=len(inv), recorded_bytes=r['bytes'],
                     bytes=sum(v[1] for v in inv.values() if v[0] == 'file'), recorded_sha256_of_inventory=r['sha256_of_inventory'],
                     sha256_of_inventory=h, identical_to_relocation_record=h == r['sha256_of_inventory'])
    print(name, out[name]['entries'], out[name]['bytes'], out[name]['identical_to_relocation_record'], flush=True)
json.dump(out, open(sys.argv[0].replace('.py', '-result.json'), 'w'), indent=1)
