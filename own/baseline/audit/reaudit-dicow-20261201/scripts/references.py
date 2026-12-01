"""Re-audit 2026-12-01: are the references of the 8 changed DiCoW conditions the official ones? Read-only; writes only argv[2].

    nice -n 10 .artifacts/env/dicow-official-torch270/bin/python -I -B audit/reaudit-dicow-20261201/scripts/references.py BASE OUT.json

1. The official metadata on disk (LibriSpeechMix lists, LibriMix metadata) equal the files pinned in locks/librispeechmix-test.json
   and locks/librimix-test.json (size and git blob id at the pinned commit).
2. LibriSpeech test-clean transcripts (*.trans.txt) equal the publisher archive's files recorded in
   evidence/inputs/librispeech-test-clean.json (SHA-256).
3. Each registered condition manifest (tools/dicow_runs.py stems) has exactly the official mixtures, and each mixture's speakers,
   transcripts and (LibriSpeechMix) delays are the official ones: LibriSpeechMix-3 against list/test-clean-3mix.jsonl (texts,
   speakers, delays); Libri2Mix / Libri3Mix against the metadata's source utterances -> LibriSpeech transcripts and speakers.
   Its SHA-256 equals the one every decode record names.
4. Every session's ref.json in all 16 decode attempts equals the manifest's supervisions (offsets applied, as lhotse's MixedCut
   does) normalized with the release's own eval_text_norm (whisper_nsf, src/txt_norm/english.py of the pristine tree).
"""
import csv
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

base = Path(sys.argv[1]).resolve()
root = (base/'.artifacts').resolve()
out_path = Path(sys.argv[2])
meta = root/'data/dicow-mixture-metadata'
TREE = root/'src/ts-asr-pristine-4f100c039dd1'
pkg = types.ModuleType('relnorm')
pkg.__path__ = [str(TREE/'src/txt_norm')]
sys.modules['relnorm'] = pkg
EnglishTextNormalizerNSF = importlib.import_module('relnorm.english').EnglishTextNormalizer
norm = EnglishTextNormalizerNSF()

report, problems = {}, []
p = lambda ok, text: ok or problems.append(text)


def blob(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


# 1. pinned metadata
pinned = {}
for family in ('librispeechmix', 'librimix'):
    lock = json.loads((base/f'locks/{family}-test.json').read_bytes())
    for item in lock['files']:
        data = (meta/family/item['path']).read_bytes()
        ok = len(data) == item['size'] and blob(data) == item['sha']
        p(ok, f"{family} {item['path']}: not the pinned file")
        pinned[f"{family}/{item['path']}"] = dict(repo=lock['repo'], commit=lock['commit'], equal_to_lock=ok)
report['pinned_metadata'] = pinned

# 2. LibriSpeech transcripts
ls = json.loads((base/'evidence/inputs/librispeech-test-clean.json').read_bytes())['files']
trans, speakers, n_trans_files = {}, {}, 0
lsdir = root/'data/libri-verified'
for name, digest in ls.items():
    if name.endswith('.trans.txt'):
        data = (lsdir/name).read_bytes()
        p(hashlib.sha256(data).hexdigest() == digest, f'{name}: transcript differs from the publisher archive')
        n_trans_files += 1
        for line in data.decode().splitlines():
            uid, text = line.split(' ', 1)
            trans[uid] = text
            speakers[uid] = uid.split('-')[0]
report['librispeech'] = dict(trans_files=n_trans_files, utterances=len(trans))
p(len(trans) == 2620, f'LibriSpeech test-clean transcripts: {len(trans)} utterances')


def load_cuts(path):
    with gzip.open(path, 'rt') as s:
        return [json.loads(line) for line in s]


def sups(cut):
    """(speaker, start, end, text) of a MixedCut's supervisions on the mixture timeline (as lhotse's MixedCut.supervisions)."""
    found = []
    for t in cut['tracks']:
        c = t['cut']
        for s in c.get('supervisions', []):
            start = t.get('offset', 0.0) + s['start']
            found.append((s['speaker'], start, start + s['duration'], s['text'], s['id']))
    return found


STEMS = {'lsmix-3': 'librispeechmix/librispeechmix_cutset_test-clean-3mix', 'libri2-both': 'librimix/librimix_cutset_libri2mix_test-clean_noisy',
         'libri2-clean': 'librimix/librimix_cutset_libri2mix_test-clean', 'libri3-clean': 'librimix/librimix_cutset_libri3mix_test-clean'}
manifests = {}
for split, stem in STEMS.items():
    path = root/'data/manifests'/(stem + '.jsonl.gz')
    cuts = load_cuts(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    entry = dict(path=str(path), sha256=digest, cuts=len(cuts))
    bad = []
    if split == 'lsmix-3':
        official = {}
        with (meta/'librispeechmix/list/test-clean-3mix.jsonl').open() as s:
            for line in s:
                o = json.loads(line)
                official[o['id'].split('/')[-1]] = o
        p(sorted(c['id'] for c in cuts) == sorted(official), 'lsmix-3: cut ids are not the official list ids')
        for c in cuts:
            o = official.get(c['id'])
            # speakers and texts exactly; delays within 1e-5 s (the manifest's offset is a float sum of padding and start,
            # e.g. 7.857329 vs the list's 7.85733 after rounding to 6 decimals)
            got = sorted((sp, tx, st) for sp, st, en, tx, _ in sups(c))
            want = sorted((sp, tx, d) for sp, d, tx in zip(o['speakers'], o['delays'], o['texts']))
            if [g[:2] for g in got] != [w[:2] for w in want] or any(abs(g[2]-w[2]) > 1e-5 for g, w in zip(got, want)):
                bad.append(c['id'])
            # the official list's texts are LibriSpeech's (source wav names)
            for w, tx in zip(o['wavs'], o['texts']):
                uid = Path(w).stem
                if trans.get(uid) != tx:
                    bad.append(c['id'] + ':' + uid)
        entry['official'] = 'NaoyukiKanda/LibriSpeechMix list/test-clean-3mix.jsonl'
    else:
        n = 3 if split.startswith('libri3') else 2
        mdfile = meta/f'librimix/metadata/Libri{n}Mix/libri{n}mix_test-clean.csv'
        rows = {r['mixture_ID']: r for r in csv.DictReader(mdfile.open())}
        p(sorted(c['id'] for c in cuts) == sorted(rows), f'{split}: cut ids are not the metadata mixture_IDs')
        for c in cuts:
            r = rows.get(c['id'])
            uids = [Path(r[f'source_{k}_path']).stem for k in range(1, n+1)]
            want = sorted((speakers[u], trans[u]) for u in uids)
            got = sorted((sp, tx) for sp, st, en, tx, _ in sups(c))
            if got != want or any(round(st, 6) != 0.0 for _, st, _, _, _ in sups(c)):
                bad.append(c['id'])
        entry['official'] = f'JorisCos/LibriMix metadata/Libri{n}Mix/libri{n}mix_test-clean.csv + LibriSpeech test-clean transcripts'
    entry['cuts_not_matching_official'] = len(bad)
    entry['first_not_matching'] = bad[:5]
    p(not bad, f'{split}: {len(bad)} cuts do not match the official metadata')
    manifests[split] = (cuts, digest)
    report[split] = entry
    print(split, entry['cuts'], 'not matching', len(bad), flush=True)

# 3b/4. records name the manifest; ref.json of every session in every decode attempt
for split, (cuts, digest) in manifests.items():
    expected = {}
    for c in cuts:
        segs = [dict(session_id=c['id'], speaker=sp, start_time=st, end_time=en, words=norm(tx)) for sp, st, en, tx, _ in sups(c)]
        expected[c['id']] = segs
    for turns in ('oracle', 'diar-direct'):
        run = f'dicow-{split}-{turns}-ctc-native'
        for side, sfx in (('a', ''), ('b', '-b')):
            T = json.loads((base/f'evidence/inputs/dicow-official-tree-condition-{side}-{run}.json').read_bytes())
            R = json.loads((base/f'evidence/inputs/dicow-official-full{sfx}-{run}.json').read_bytes())
            p(T['manifest_sha256'] == R['manifest_sha256'] == digest, f'{run} {side}: records name another manifest')
            wer_dir = Path(T['official_all_session_wer']).parent/'wer'
            bad = []
            for sid, segs in expected.items():
                ref = json.loads((wer_dir/sid/'ref.json').read_bytes())
                key = lambda s: (s['speaker'], round(float(s['start_time']), 4), round(float(s['end_time']), 4), s['words'], s['session_id'])
                if sorted(map(key, ref)) != sorted(map(key, segs)):
                    bad.append(sid)
            report.setdefault('ref_json', {})[f'{run} {side}'] = dict(sessions=len(expected), ref_json_not_equal_manifest=len(bad), first=bad[:5])
            p(not bad, f'{run} {side}: {len(bad)} ref.json differ from the normalized manifest supervisions')
            print(run, side, 'ref.json differing', len(bad), flush=True)

report['problems'] = problems
out_path.write_text(json.dumps(report, indent=1) + '\n')
print('problems', problems[:10])
