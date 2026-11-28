#!/usr/bin/env python3
"""Compare the repository's LibriSpeechMix reference cutsets with the official NaoyukiKanda/LibriSpeechMix lists:
IDs, source utterances, delays (offsets), speakers and texts. Read-only."""
import gzip, json, sys
from pathlib import Path
data = Path('/home/yereum/speech-official-XyMSS1/data')
res = {}
for n in (1, 2, 3):
    lst = [json.loads(l) for l in open(data/f'dicow-mixture-metadata/librispeechmix/list/test-clean-{n}mix.jsonl')]
    off = {d['id'].split('/')[-1]: d for d in lst}
    with gzip.open(data/f'manifests/librispeechmix/librispeechmix_cutset_test-clean-{n}mix.jsonl.gz', 'rt') as f:
        cuts = [json.loads(l) for l in f]
    problems = []
    words_official = words_manifest = 0
    ids = []
    for c in cuts:
        cid = c['id']
        ids.append(cid)
        o = off.get(cid)
        if o is None:
            problems.append(('not in official list', cid)); continue
        if c['type'] == 'MixedCut':
            tracks = [t for t in c['tracks'] if t['type'] != 'PaddingCut']
            sup = [(t['cut']['id'], round(t['offset'], 6), t['cut']['supervisions'][0]['speaker'], t['cut']['supervisions'][0]['text'])
                   for t in tracks for _ in [0]]
            nsup = sum(len(t['cut']['supervisions']) for t in tracks)
        else:
            sup = [(c['recording']['id'], 0.0, s['speaker'], s['text']) for s in c['supervisions']]
            nsup = len(c['supervisions'])
        offi = [(Path(w).stem, round(dl, 6), sp, tx) for w, dl, sp, tx in zip(o['wavs'], o['delays'], o['speakers'], o['texts'])]
        if sorted(sup, key=lambda x: x[0]) != sorted(offi, key=lambda x: x[0]):
            # tolerate tiny delay rounding
            a = sorted(sup, key=lambda x: x[0]); b = sorted(offi, key=lambda x: x[0])
            if [(x[0], x[2], x[3]) for x in a] != [(x[0], x[2], x[3]) for x in b] or any(abs(x[1]-y[1]) > 1e-4 for x, y in zip(a, b)):
                problems.append(('content differs', cid, a, b))
        if nsup != len(o['wavs']):
            problems.append(('supervision count', cid, nsup, len(o['wavs'])))
        words_official += sum(len(t.split()) for t in o['texts'])
        words_manifest += sum(len(x[3].split()) for x in sup)
    res[f'{n}mix'] = dict(official=len(lst), manifest=len(cuts), unique_manifest_ids=len(set(ids)),
                          missing_from_manifest=len(set(off) - set(ids)), problems=len(problems), first_problems=problems[:3],
                          raw_words_official=words_official, raw_words_manifest=words_manifest)
print(json.dumps(res, indent=1, default=str))
