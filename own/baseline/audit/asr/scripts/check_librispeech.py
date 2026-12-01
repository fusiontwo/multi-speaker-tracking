#!/usr/bin/env python3
"""md5 of test-clean.tar.gz (OpenSLR SLR12 publishes 32fa31d27d2e1cad72775fee3f4849a9) and member-by-member comparison
with the extracted flac files used by the LibriSpeechMix cutsets."""
import hashlib, tarfile, json, gzip
from pathlib import Path
d = Path('/home/yereum/speech-official-XyMSS1/data')
arc = d/'libri/test-clean.tar.gz'
md5 = hashlib.md5()
with open(arc, 'rb') as f:
    for c in iter(lambda: f.read(1 << 22), b''): md5.update(c)
members = {}
with tarfile.open(arc, 'r:gz') as t:
    for m in t:
        if m.isfile() and m.name.endswith('.flac'):
            members[m.name.split('LibriSpeech/', 1)[1]] = hashlib.sha256(t.extractfile(m).read()).hexdigest()
used = set()
with gzip.open(d/'manifests/librispeechmix/librispeechmix_cutset_test-clean-2mix.jsonl.gz', 'rt') as f:
    for l in f:
        c = json.loads(l)
        for t in c['tracks']:
            if t['type'] == 'MonoCut':
                used.add(t['cut']['recording']['sources'][0]['source'])
ok = bad = 0; outside = []
for s in sorted(used):
    rel = s.split('LibriSpeech/', 1)[1]
    if rel not in members: outside.append(s); continue
    ok += hashlib.sha256(Path(s).read_bytes()).hexdigest() == members[rel]
    bad += hashlib.sha256(Path(s).read_bytes()).hexdigest() != members[rel]
print(json.dumps(dict(archive_md5=md5.hexdigest(), official_md5='32fa31d27d2e1cad72775fee3f4849a9', archive_flac_members=len(members),
                      lsmix2_sources=len(used), identical_to_archive=ok, different=bad, not_in_archive=len(outside))))
