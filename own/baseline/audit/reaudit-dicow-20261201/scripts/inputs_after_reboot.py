"""Re-audit 2026-12-01: the audio the decodes read. The WHAM noise of Libri2Mix both lives in tmpfs (/dev/shm/official-wham-*), which
the 2026-11-30 19:44 reboot cleared and the boot restore re-created; Libri2Mix both DiariZen decode b (attempt-002) ran after it.
Checks, read-only: every noise file the Libri2Mix-both cutset references hashes to the recorded value (base noise: the WHAM manifest
bound by dicow-libri2-both-waveforms.json; extended noise: that record's extended_noise_sha256) and was last modified before the
decode started; every LibriSpeech file the four cutsets reference hashes to the publisher archive record. Writes argv[1]."""
import gzip, hashlib, json, os, sys
from pathlib import Path
base = Path(__file__).resolve().parents[3]
root = (base/'.artifacts').resolve()
sha = lambda p: hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest()
rec = json.loads((base/'evidence/inputs/dicow-libri2-both-waveforms.json').read_bytes())
wham = root/'data/wham-test'
out, problems = {}, []
p = lambda ok, t: ok or problems.append(t)
p(sha(wham/'manifest.json') == rec['raw_wham_manifest_sha256'], 'WHAM manifest differs from the waveform record')
files = {r['member']: r for r in json.loads((wham/'manifest.json').read_bytes())['files']}
cutset = root/'data/manifests/librimix/librimix_cutset_libri2mix_test-clean_noisy.jsonl.gz'
p(sha(cutset) == rec['cutset_sha256'], 'Libri2Mix both cutset differs from the waveform record')
T = json.loads((base/'evidence/inputs/dicow-official-tree-condition-b-dicow-libri2-both-diar-direct-ctc-native.json').read_bytes())
start_b = T['started_unix']
n_base = n_ext = 0; latest = 0
for line in gzip.open(cutset, 'rt'):
    c = json.loads(line)
    row = rec['rows'][c['id']]
    src = Path(c['tracks'][-1]['cut']['recording']['sources'][0]['source'])
    latest = max(latest, src.stat().st_mtime)
    if row['extended']:
        n_ext += 1
        p(sha(src) == row['extended_noise_sha256'], f"{c['id']}: extended noise differs")
    else:
        n_base += 1
        f = files[row['noise_member']]
        p(src == wham/f['file'] and sha(src) == f['sha256'], f"{c['id']}: base noise differs")
out['libri2_both_noise'] = dict(base_checked=n_base, extended_checked=n_ext, realpath=os.path.realpath(wham),
                                latest_mtime_unix=latest, decode_b_started_unix=start_b, all_modified_before_decode_b=latest < start_b)
p(latest < start_b, 'a noise file changed after decode b started')
ls = json.loads((base/'evidence/inputs/librispeech-test-clean.json').read_bytes())['files']
lsdir = root/'data/libri-verified'
seen = set()
for stem in ('librispeechmix/librispeechmix_cutset_test-clean-3mix', 'librimix/librimix_cutset_libri2mix_test-clean_noisy',
             'librimix/librimix_cutset_libri2mix_test-clean', 'librimix/librimix_cutset_libri3mix_test-clean'):
    for line in gzip.open(root/'data/manifests'/(stem + '.jsonl.gz'), 'rt'):
        for t in json.loads(line)['tracks']:
            r = t['cut'].get('recording')
            if r and 'LibriSpeech' in r['sources'][0]['source']:
                seen.add(r['sources'][0]['source'])
bad = [s for s in seen if ls.get(str(Path(s).relative_to(lsdir))) != sha(s)]
out['librispeech_sources'] = dict(files=len(seen), differing=len(bad), realpath=os.path.realpath(lsdir))
p(not bad, f'{len(bad)} LibriSpeech sources differ')
out['problems'] = problems
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
