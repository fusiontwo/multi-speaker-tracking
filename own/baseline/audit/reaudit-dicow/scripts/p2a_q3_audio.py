"""Re-audit phase 2a, question 3: the audio the AMI condition manifests point to equals evidence/inputs/ami-recordings.json (sha256,
frames), and every LibriSpeech source of the LibriSpeechMix manifests has the sha256 recorded in evidence/inputs/librispeech-test-clean.json
(per-file digests taken from the OpenSLR archive whose md5 is checked here against openslr.org's md5sum.txt, saved in
out/phase2a/remote/openslr12-md5sum.txt). Read-only.
Writes audit/reaudit-dicow/out/phase2a/q3_audio.json."""
import gzip, hashlib, json
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = Path('/home/yereum/speech-official-XyMSS1')
known = {(r['session'], r['channel']): r for r in json.loads((base/'evidence/inputs/ami-recordings.json').read_bytes())}
res = {}
for ch, m in (('sdm', 'ami/ami-sdm_cutset_test'), ('ihm', 'ami/ami-ihm-mix_cutset_test')):
    out = []
    for c in map(json.loads, gzip.open(root/'data/manifests'/(m+'.jsonl.gz'), 'rt')):
        src = Path(c['recording']['sources'][0]['source'])
        session = src.name.split('.')[0]
        h = hashlib.sha256()
        with src.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
        k = known.get((session, ch))
        out.append(dict(session=session, source=str(src), sha256_equal=bool(k) and h.hexdigest() == k['sha256'],
                        frames_equal=bool(k) and c['recording']['num_samples'] == k['frames']))
    res[ch] = dict(recordings=len(out), all_equal=all(o['sha256_equal'] and o['frames_equal'] for o in out), rows=out)
    print(ch, len(out), res[ch]['all_equal'])
for split in ('test-clean-1mix', 'test-clean-2mix'):
    srcs = set()
    for c in map(json.loads, gzip.open(root/'data/manifests/librispeechmix'/f'librispeechmix_cutset_{split}.jsonl.gz', 'rt')):
        for t in (c['tracks'] if c['type'] == 'MixedCut' else [{'cut': c}]):
            if 'recording' in t['cut']:
                srcs.add(t['cut']['recording']['sources'][0]['source'])
    ls = json.loads((base/'evidence/inputs/librispeech-test-clean.json').read_bytes())
    publisher = dict(l.split()[::-1] for l in (base/'audit/reaudit-dicow/out/phase2a/remote/openslr12-md5sum.txt').read_text().splitlines() if l.strip())
    bad = [s for s in srcs if hashlib.sha256(Path(s).read_bytes()).hexdigest() != ls['files'].get(str(Path(s).relative_to(root/'data/libri-verified')))]
    res[split] = dict(sources=len(srcs), all_under_libri_verified=all(s.startswith(str(root/'data/libri-verified/LibriSpeech/test-clean')) for s in srcs),
                      missing=sum(not Path(s).is_file() for s in srcs), sha256_differing_from_archive_record=len(bad), examples=bad[:3],
                      record_archive_md5=ls['archive_md5'], openslr_md5=publisher.get('test-clean.tar.gz'),
                      archive_md5_equals_publisher=ls['archive_md5'] == publisher.get('test-clean.tar.gz'))
    print(split, res[split])
(base/'audit/reaudit-dicow/out/phase2a/q3_audio.json').write_text(json.dumps(res, indent=1)+'\n')
