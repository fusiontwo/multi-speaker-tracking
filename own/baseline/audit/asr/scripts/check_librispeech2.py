import hashlib, json, gzip
from pathlib import Path
rec = json.loads(Path('/home/yereum/proj/multi-speaker/own/baseline/evidence/inputs/librispeech-test-clean.json').read_bytes())
files = rec['files']
used = set()
for n in (1, 2, 3):
    with gzip.open(f'/home/yereum/speech-official-XyMSS1/data/manifests/librispeechmix/librispeechmix_cutset_test-clean-{n}mix.jsonl.gz', 'rt') as f:
        for l in f:
            c = json.loads(l)
            tracks = c['tracks'] if c['type'] == 'MixedCut' else [dict(type='MonoCut', cut=c)]
            for t in tracks:
                if t['type'] == 'MonoCut':
                    used.add(t['cut']['recording']['sources'][0]['source'])
ok = bad = miss = 0
for s in sorted(used):
    key = 'LibriSpeech/' + s.split('LibriSpeech/', 1)[1]
    if key not in files: miss += 1; continue
    h = hashlib.sha256(Path(s).read_bytes()).hexdigest()
    ok += h == files[key]; bad += h != files[key]
print(json.dumps(dict(recorded_archive_md5=rec['archive_md5'], recorded_flac=sum(k.endswith('.flac') for k in files),
                      sources_used_by_lsmix_1_2_3=len(used), match=ok, mismatch=bad, not_recorded=miss)))
