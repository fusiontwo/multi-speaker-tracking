"""Re-audit phase 2b (copy of p2a_q3_emma_ami.py for the AMI DiariZen-segment runs, real_diar reference):\nRe-audit phase 2a, question 3 (AMI): the official decodes' references and scores against the official EMMA sources.

    CUDA_VISIBLE_DEVICES= .artifacts/env/dicow-official-torch270/bin/python -B -I audit/reaudit-dicow/scripts/p2a_q3_emma_ami.py WORKDIR

1. Provenance: every local EMMA file used (docs/emma/ami-*.json, docs/emma-scorer/{leaderboard_server,utils}.py, tasks_metadata.json,
   txt_norm/*) has the git blob id the EMMA Space lists at the pinned commit (HF API listings saved in out/phase2a/remote/) and the
   SHA-256 of locks/dicow-emma-reference.json / locks/dicow-emma-scorer.json.
2. References: for AMI SDM and IHM-mix oracle, installations a and b, each official session's ref.json (written by the release from
   the condition manifest) is compared with the EMMA reference of that meeting, both normalised by EMMA's own normaliser (applied
   to the EMMA side; the release's ref.json is already normalised by the identical whisper_nsf normaliser and is normalised again
   so both sides went through the same function): segments as (speaker, start, end) multisets, words per segment, word totals.
3. Scorer: EMMA's own evaluator (LeaderboardServer._evaluate_dataset, normalize=True, collar 5, a copy of the pinned scorer
   imported from WORKDIR so nothing is written under .artifacts) on the official tcp_wer_hyp.json of all 16 meetings against the
   EMMA reference, compared with the official all_session_wer.csv totals.
Writes audit/reaudit-dicow/out/phase2a/q3_emma_ami.json only.
"""
import csv
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = Path('/home/yereum/speech-official-XyMSS1')
work = Path(sys.argv[1])
remote = base/'audit/reaudit-dicow/out/phase2a/remote'
blob = lambda b: hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()
sha = lambda b: hashlib.sha256(b).hexdigest()
res = {'provenance': {}, 'conditions': {}}

# 1. provenance against the remote listing and the locks
listing = {}
for f in remote.glob('hf-tree-*.json'):
    for e in json.loads(f.read_bytes()):
        if e['type'] == 'file':
            listing[e['path']] = e['oid']
locks = {}
for lk in ('locks/dicow-emma-reference.json', 'locks/dicow-emma-scorer.json'):
    d = json.loads((base/lk).read_bytes())
    assert d['commit'] == '8a0516cc6b07376dd40dfdf79f1903c3fe9d556a'
    locks.update({x['path']: x['sha256'] for x in d['files']})
local = {'references/single_channel_gt_diar/ami-sdm.json': root/'docs/emma/ami-sdm.json',
         'references/single_channel_gt_diar/ami-ihm-mix.json': root/'docs/emma/ami-ihm-mix.json',
         'references/single_channel_real_diar/ami-sdm.json': root/'docs/emma-scorer/references/single_channel_real_diar/ami-sdm.json',
         'references/single_channel_real_diar/ami-ihm-mix.json': root/'docs/emma-scorer/references/single_channel_real_diar/ami-ihm-mix.json',
         'leaderboard_server.py': root/'docs/emma-scorer/leaderboard_server.py', 'utils.py': root/'docs/emma-scorer/utils.py',
         'tasks_metadata.json': root/'docs/emma-scorer/tasks_metadata.json'}
for f in ('__init__.py', 'basic.py', 'english.py', 'english.json', 'pre_english.json'):
    local[f'txt_norm/{f}'] = root/'docs/emma-scorer/txt_norm'/f
for path, p in local.items():
    data = p.read_bytes()
    res['provenance'][path] = dict(local=str(p), remote_blob=listing.get(path), local_blob=blob(data),
                                   blob_equal=listing.get(path) == blob(data), lock_sha256_equal=locks.get(path) in (None, sha(data)),
                                   in_lock=path in locks)
# 3. a private copy of the pinned scorer (no bytecode, nothing written under .artifacts)
scorer = work/'emma-scorer'
if scorer.exists():
    shutil.rmtree(scorer)
scorer.mkdir(parents=True)
for f in ('leaderboard_server.py', 'utils.py', 'tasks_metadata.json'):
    shutil.copy(root/'docs/emma-scorer'/f, scorer/f)
shutil.copytree(root/'docs/emma-scorer/txt_norm', scorer/'txt_norm', ignore=shutil.ignore_patterns('__pycache__'))
for path, p in local.items():
    if not path.startswith('references') and (scorer/path).is_file():
        assert blob((scorer/path).read_bytes()) == listing[path], path
sys.dont_write_bytecode = True
sys.path.insert(0, str(scorer))
import meeteval  # noqa: E402
from leaderboard_server import LeaderboardServer  # noqa: E402
import leaderboard_server as LS  # noqa: E402
assert Path(LS.__file__).resolve().parent == scorer.resolve()
norm = LeaderboardServer.__new__(LeaderboardServer)
from txt_norm import get_text_norm  # noqa: E402
tn = get_text_norm('whisper_nsf')

for dataset, run in (('ami-sdm', 'dicow-ami-sdm-diar-direct-ctc-native'), ('ami-ihm-mix', 'dicow-ami-ihm-diar-direct-ctc-native')):
    # DiariZen-segment conditions: EMMA's single_channel_real_diar reference (same blob as gt_diar upstream, checked above)
    reference = root/'docs/emma-scorer/references/single_channel_real_diar'/f'{dataset}.json'
    refs = meeteval.io.load(reference).groupby('session_id')
    manifest = root/'data/manifests/ami'/f'{dataset}_cutset_test.jsonl.gz'
    names = {}
    for cut in map(json.loads, gzip.open(manifest, 'rt')):
        native_id = cut['recording']['id']
        original, = {s['recording_id'] for s in cut['supervisions']}
        names[native_id] = native_id if native_id in refs else original
    assert sorted(names.values()) == sorted(refs) and len(names) == 16
    for inst in 'ab':
        rp = base/'evidence/inputs'/f'dicow-official-tree-condition-{inst}-{run}.json'
        if not rp.is_file():
            res['conditions'][f'{run}:{inst}'] = 'no record yet'; print(run, inst, 'no record yet'); continue
        rec = json.loads(rp.read_bytes())
        table = Path(rec['official_all_session_wer'])
        rows = {r['session_id']: r for r in csv.DictReader(table.open())}
        wer = table.parent/'wer'
        per = {}
        hyps, refsegs = [], []
        tot = Counter()
        for sid, pub in sorted(names.items()):
            ours = json.loads((wer/sid/'ref.json').read_bytes())
            emma = [dict(s) for s in refs[pub]]
            key = lambda s: (str(s['speaker']), round(float(s['start_time']), 3), round(float(s['end_time']), 3))
            o_seg = Counter(key(s) for s in ours)
            e_seg = Counter(key(s) for s in emma)
            o_words = Counter((key(s), tn(s['words'])) for s in ours)
            e_words = Counter((key(s), tn(s['words'])) for s in emma)
            ow = sum(len(tn(s['words']).split()) for s in ours)
            ew = sum(len(tn(s['words']).split()) for s in emma)
            per[sid] = dict(public_id=pub, segments=[len(ours), len(emma)], timing_only_ours=sum((o_seg - e_seg).values()),
                            timing_only_emma=sum((e_seg - o_seg).values()), word_segments_differing=sum((o_words - e_words).values()),
                            words=[ow, ew], csv_length=int(float(rows[sid]['tcp_length'])),
                            examples=[list(x) for x in list((o_words - e_words).elements())[:2]] + [list(x) for x in list((e_words - o_words).elements())[:2]])
            tot.update(ours_words=ow, emma_words=ew, timing_diff=per[sid]['timing_only_ours'] + per[sid]['timing_only_emma'],
                       word_diff=per[sid]['word_segments_differing'])
            for seg in meeteval.io.load(wer/sid/'tcp_wer_hyp.json'):
                assert seg['session_id'] == sid
                hyps.append(dict(seg, session_id=pub))
            refsegs += refs[pub]
        with tempfile.TemporaryDirectory(dir=work) as w:
            server = LeaderboardServer(reference_base_path=reference.parent, tasks_metadata_path=scorer/'tasks_metadata.json',
                                       local_leaderboard_path=w)
            out = server._evaluate_dataset(meeteval.io.SegLST(hyps), meeteval.io.SegLST(refsegs), normalize=True)
        native = [sum(int(float(r['tcp_errors'])) for r in rows.values()), sum(int(float(r['tcp_length'])) for r in rows.values())]
        emma_counts = [int(out['tcp_errors']), int(out['tcp_length'])]
        res['conditions'][f'{run}:{inst}'] = dict(
            emma_reference=str(reference), emma_reference_sha256=sha(reference.read_bytes()), sessions=len(per),
            reference_word_totals=dict(official_ref_json=tot['ours_words'], emma=tot['emma_words']),
            segments_with_timing_or_speaker_difference=tot['timing_diff'], segments_with_word_difference=tot['word_diff'],
            official_tcp=native, official_tcpWER=100*native[0]/native[1], emma_evaluator_tcp=emma_counts,
            emma_evaluator_tcpWER=float(out['tcp_wer'])*100, count_difference=[emma_counts[0]-native[0], emma_counts[1]-native[1]],
            per_session=per)
        print(run, inst, 'ref words', tot['ours_words'], tot['emma_words'], 'timing diffs', tot['timing_diff'], 'word diffs', tot['word_diff'],
              'official', native, 'emma', emma_counts, round(float(out['tcp_wer'])*100, 5), flush=True)
(base/'audit/reaudit-dicow/out/phase2b2'/('q3_emma_ami_diar.json' if meeteval.__version__ == '0.4.2' else f'q3_emma_ami_diar-meeteval-{meeteval.__version__}.json')).write_text(json.dumps(res, indent=1, default=str)+'\n')
print({k: (v['blob_equal'], v['lock_sha256_equal']) for k, v in res['provenance'].items()})
