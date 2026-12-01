"""Re-audit phase 2a, question 3 (LibriSpeechMix 1 and 2): references against the official LibriSpeechMix lists, the manifests'
provenance, and EMMA's evaluator on the official hypotheses.

    CUDA_VISIBLE_DEVICES= .artifacts/env/dicow-official-torch270/bin/python -B -I audit/reaudit-dicow/scripts/p2a_q3_lsmix.py WORKDIR

WORKDIR must hold the scorer copy made by p2a_q3_emma_ami.py (WORKDIR/emma-scorer, blob-checked there against the EMMA Space).
1. The local official lists (data/dicow-mixture-metadata/librispeechmix/list/test-clean-{1,2}mix.jsonl) have the git blob ids of
   locks/librispeechmix-test.json and of GitHub NaoyukiKanda/LibriSpeechMix @ 869aa26 (out/phase2a/remote/gh-lsmix-tree.json).
2. Condition manifest vs list, per mixture: same mixture ids (every list item once), per speaker the list's speaker id, text (raw),
   offset (= delay) and duration (list durations) equal to the manifest's supervision, and the source file = the list's wav
   (flac in place of wav).
3. Each official decode's per-session ref.json (oracle and DiariZen conditions, a and b) vs the list: speakers, start = delay,
   end = delay + duration, words = whisper_nsf(list text).
4. EMMA's evaluator (pinned copy) on the official tcp_wer_hyp.json against the EMMA LibriSpeechMix reference (blob-checked),
   compared with the official totals.
Writes audit/reaudit-dicow/out/phase2a/q3_lsmix.json only.
"""
import csv
import gzip
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = Path('/home/yereum/speech-official-XyMSS1')
work = Path(sys.argv[1])
blob = lambda b: hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()
sys.dont_write_bytecode = True
sys.path.insert(0, str(work/'emma-scorer'))
import meeteval  # noqa: E402
from leaderboard_server import LeaderboardServer  # noqa: E402
from txt_norm import get_text_norm  # noqa: E402
tn = get_text_norm('whisper_nsf')
lock = {f['path']: f['sha'] for f in json.loads((base/'locks/librispeechmix-test.json').read_bytes())['files']}
gh = {e['path']: e['sha'] for e in json.loads((base/'audit/reaudit-dicow/out/phase2a/remote/gh-lsmix-tree.json').read_bytes())['tree']}
hf = {}
for f in (base/'audit/reaudit-dicow/out/phase2a/remote').glob('hf-tree-*.json'):
    hf.update({e['path']: e['oid'] for e in json.loads(f.read_bytes()) if e['type'] == 'file'})
sups = lambda c: c.get('supervisions', []) if c['type'] != 'MixedCut' else [s for t in c['tracks'] for s in t['cut'].get('supervisions', [])]
res = {}
for split in ('test-clean-1mix', 'test-clean-2mix'):
    lp = root/'data/dicow-mixture-metadata/librispeechmix/list'/f'{split}.jsonl'
    data = lp.read_bytes()
    entry = dict(list=str(lp), list_blob=blob(data), lock_blob=lock[f'list/{split}.jsonl'], github_blob=gh[f'list/{split}.jsonl'])
    entry['list_provenance_ok'] = entry['list_blob'] == entry['lock_blob'] == entry['github_blob']
    items = {json.loads(l)['id'].split('/')[1]: json.loads(l) for l in data.decode().splitlines() if l.strip()}
    manifest = root/'data/manifests/librispeechmix'/f'librispeechmix_cutset_{split}.jsonl.gz'
    cuts = [json.loads(l) for l in gzip.open(manifest, 'rt')]
    # 2. manifest vs list
    bad_manifest = []
    session_of = {}
    for c in cuts:
        it = items.get(c['id'])
        if it is None:
            bad_manifest.append((c['id'], 'not in list')); continue
        session_of[c['id']] = c['id'] if c['type'] == 'MixedCut' else c['recording']['id']
        if c['type'] == 'MixedCut':
            tracks = [t for t in c['tracks'] if t['type'] != 'PaddingCut']
            got = sorted((s['speaker'], s['text'], round(t.get('offset', 0) + s['start'], 4), round(s['duration'], 4),
                          Path(t['cut']['recording']['sources'][0]['source']).stem) for t in tracks for s in t['cut']['supervisions'])
        else:
            got = sorted((s['speaker'], s['text'], round(s['start'], 4), round(s['duration'], 4), Path(c['recording']['sources'][0]['source']).stem)
                         for s in c['supervisions'])
        want = sorted((sp, tx, round(d, 4), round(du, 4), Path(w).stem) for sp, tx, d, du, w in
                      zip(it['speakers'], it['texts'], it['delays'], it['durations'], it['wavs']))
        if got != want:
            bad_manifest.append((c['id'], got[:2], want[:2]))
    entry['manifest'] = dict(path=str(manifest), sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), cuts=len(cuts),
                             list_items=len(items), every_list_item_once=sorted(c['id'] for c in cuts) == sorted(items),
                             cuts_differing_from_list=len(bad_manifest), examples=bad_manifest[:3])
    # 3. official ref.json vs list
    emma_ref_path = root/'docs/emma'/f'librispeechmix_{split}.json'
    emma_blob = blob(emma_ref_path.read_bytes())
    entry['emma_reference'] = dict(path=str(emma_ref_path), blob=emma_blob,
                                   space_blob=hf.get(f'references/single_channel_gt_diar/librispeechmix_{split}.json'))
    emma_refs = meeteval.io.load(emma_ref_path).groupby('session_id')
    kind = split.split('-')[-1]
    for cond, run in (('oracle', f'dicow-lsmix-{kind[0]}-oracle-ctc-native'), ('diarizen', f'dicow-lsmix-{kind[0]}-diar-direct-ctc-native')):
        for inst in 'ab':
            rec = json.loads((base/'evidence/inputs'/f'dicow-official-tree-condition-{inst}-{run}.json').read_bytes())
            table = Path(rec['official_all_session_wer'])
            rows = {r['session_id']: r for r in csv.DictReader(table.open())}
            wer = table.parent/'wer'
            bad, words = [], 0
            hyps, refs = [], []
            for cid, sid in session_of.items():
                it = items[cid]
                ours = json.loads((wer/sid/'ref.json').read_bytes())
                got = sorted((s['speaker'], round(float(s['start_time']), 4), round(float(s['end_time']), 4), s['words']) for s in ours)
                want = sorted((sp, round(d, 4), round(d + du, 4), tn(tx)) for sp, tx, d, du in zip(it['speakers'], it['texts'], it['delays'], it['durations']))
                if got != want:
                    bad.append((sid, got, want))
                words += sum(len(s['words'].split()) for s in ours)
                pub = f'{split}-{cid}'
                for seg in meeteval.io.load(wer/sid/'tcp_wer_hyp.json'):
                    hyps.append(dict(seg, session_id=pub))
                refs += emma_refs[pub]
            with tempfile.TemporaryDirectory(dir=work) as w:
                server = LeaderboardServer(reference_base_path=emma_ref_path.parent, tasks_metadata_path=work/'emma-scorer/tasks_metadata.json',
                                           local_leaderboard_path=w)
                out = server._evaluate_dataset(meeteval.io.SegLST(hyps), meeteval.io.SegLST(refs), normalize=True)
            native = [sum(int(float(r['tcp_errors'])) for r in rows.values()), sum(int(float(r['tcp_length'])) for r in rows.values())]
            emma = [int(out['tcp_errors']), int(out['tcp_length'])]
            entry[f'{run}:{inst}'] = dict(sessions=len(rows), ref_sessions_differing_from_list=len(bad), examples=[list(map(str, b)) for b in bad[:2]],
                                         ref_words=words, official_tcp=native, emma_evaluator_tcp=emma, count_difference=[emma[0]-native[0], emma[1]-native[1]],
                                         emma_tcpWER=float(out['tcp_wer'])*100)
            print(split, run, inst, 'ref differs', len(bad), 'words', words, 'official', native, 'emma', emma, flush=True)
    res[split] = entry
    print(split, 'list ok', entry['list_provenance_ok'], 'manifest diffs', entry['manifest']['cuts_differing_from_list'],
          'emma ref blob ok', entry['emma_reference']['blob'] == entry['emma_reference']['space_blob'], flush=True)
(base/'audit/reaudit-dicow/out/phase2a'/('q3_lsmix.json' if meeteval.__version__ == '0.4.2' else f'q3_lsmix-meeteval-{meeteval.__version__}.json')).write_text(json.dumps(res, indent=1, default=str)+'\n')
