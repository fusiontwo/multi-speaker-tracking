"""NOTSOFAR-1 SC reference: (1) local eval annotations/audio vs microsoft/NOTSOFAR@ba8fd0f (downloaded JSON, paths-info for wav);
(2) official CHiME-8 normalization (chime-utils 1528824 normalize_notsofar1_annotation + get_txt_norm('chime8')) of the official
JSONs, rendered as RTTM the way tools/diarizen_nsf_reference.py documents, compared byte for byte with the scored reference;
(3) DiariZen's released NSF/train_sc RTTM vs raw and normalized 240501.1_train annotations (timings and speaker partitions).
Usage: <python with lhotse/jiwer> -I nsf_reference_check.py <artifacts> <audit out dir> <out.json>"""
import hashlib, json, sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
root, od, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(root / 'src/chime-utils'))
from chime_utils.dgen.notsofar1 import normalize_notsofar1_annotation
from chime_utils.dgen.utils import get_mappings
from chime_utils.text_norm import get_txt_norm
sha = lambda b: hashlib.sha256(b).hexdigest()
blob = lambda b: hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()
maps = get_mappings('chime8'); sessions = maps['sessions_map']['notsofar1']; spk = maps['spk_map']['notsofar1']
norm = get_txt_norm('chime8')
local = root / 'data/nsf-audio/benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG'
rows = json.loads((root / 'data/diarization-benchmarks/nsf/manifest.json').read_text())
info = {}
for line in (od / 'nsf/paths_info.jsonl').read_text().splitlines():
    if line.strip():
        for x in json.loads(line):
            info[x['path']] = x
res = dict(eval_meetings_official=len(list((od / 'nsf/eval_json').glob('*.json'))), manifest_rows=len(rows))
# (1) inputs
json_bad, wav_bad, manifest_bad = [], [], []
for r in rows:
    m, d = r['uid'].split('_sc_')
    off = (od / 'nsf/eval_json' / (m + '.json')).read_bytes()
    if (local / m / 'gt_transcription.json').read_bytes() != off:
        json_bad.append(m)
    p = f'benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG/{m}/sc_{d}/ch0.wav'
    x = info.get(p, {})
    w = local / m / f'sc_{d}' / 'ch0.wav'
    h = hashlib.sha256()
    with open(w, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    if not x.get('lfs') or x['lfs']['oid'] != h.hexdigest() or x['size'] != w.stat().st_size:
        wav_bad.append(r['uid'])
    if r['sha256'] != h.hexdigest() or Path(r['file']).resolve() != w.resolve():
        manifest_bad.append(r['uid'])
res.update(local_json_differs_from_official=sorted(set(json_bad)), wav_not_equal_official_lfs=wav_bad, manifest_file_or_hash_differs=manifest_bad,
           meetings_in_manifest=len({r['uid'].split('_sc_')[0] for r in rows}))
# (2) derivation
ref_dir = root / 'data/diarizen-nsf-reference'
pieces, per_bad, native_bad, stats = [], [], [], []
for r in rows:
    uid = r['uid']; m, d = uid.split('_sc_')
    raw = json.loads((od / 'nsf/eval_json' / (m + '.json')).read_bytes(), parse_float=Decimal)
    kept = [e for e in raw if norm(e['text'])]
    text = ''.join(f"SPEAKER {uid} 1 {e['start_time']} {e['end_time'] - e['start_time']} <NA> <NA> {e['speaker_id']} <NA> <NA>\n" for e in kept)
    pieces.append(text)
    if (ref_dir / (uid + '.rttm')).read_text() != text:
        per_bad.append(uid)
    # the official function's normalized output (sorted, mapped speakers) has the same turns
    _, normalized = normalize_notsofar1_annotation(json.loads((od / 'nsf/eval_json' / (m + '.json')).read_bytes(), parse_float=Decimal),
                                                  sessions[f'{m}_{d}_sc'], norm, spk)
    a = Counter((Decimal(t['start_time']), Decimal(t['end_time']), t['speaker']) for t in normalized)
    b = Counter((e['start_time'], e['end_time'], spk[e['speaker_id']]) for e in kept)
    if a != b:
        native_bad.append(uid)
    stats.append(dict(uid=uid, raw=len(raw), kept=len(kept), speakers=len({e['speaker_id'] for e in kept}),
                      raw_speech=float(sum(e['end_time'] - e['start_time'] for e in raw)), kept_speech=float(sum(e['end_time'] - e['start_time'] for e in kept)),
                      seconds=r['frames'] / 16000))
combined = ''.join(pieces).encode()
used = (ref_dir / 'rttm').read_bytes()
res.update(derived_sha256=sha(combined), used_sha256=sha(used), used_equals_derivation=used == combined, per_file_mismatch=per_bad,
           official_function_turns_differ=native_bad, turns_raw=sum(s['raw'] for s in stats), turns_kept=sum(s['kept'] for s in stats),
           speech_raw_s=round(sum(s['raw_speech'] for s in stats), 3), speech_kept_s=round(sum(s['kept_speech'] for s in stats), 3),
           speakers_min=min(s['speakers'] for s in stats), speakers_max=max(s['speakers'] for s in stats),
           hours=round(sum(s['seconds'] for s in stats) / 3600, 2), recordings=len(stats))
# (3) DiariZen's released training reference
inv = {v: k for k, v in sessions.items()}
dz = defaultdict(list)
for line in (root / 'src/diarizen/recipes/diar_ssl/data/NSF/train_sc/rttm').read_text().splitlines():
    f = line.split(); s, du = Decimal(f[3]), Decimal(f[4]); dz[f[1]].append((s, s + du, f[7]))
def parts(ev):
    g = defaultdict(list)
    for s, e, w in ev:
        g[w].append((s, e))
    return sorted(tuple(sorted(v)) for v in g.values())
tr = Counter()
for uid, turns in dz.items():
    meeting = '_'.join(inv[uid].split('_')[:2])
    raw = json.loads((od / 'nsf/train_json' / (meeting + '.json')).read_bytes(), parse_float=Decimal)
    kept = [e for e in raw if norm(e['text'])]
    pub = Counter((s, e) for s, e, _ in turns)
    tr['sessions'] += 1
    tr['raw_time_equal'] += Counter((e['start_time'], e['end_time']) for e in raw) == pub
    tr['normalized_time_equal'] += Counter((e['start_time'], e['end_time']) for e in kept) == pub
    tr['normalized_partition_equal'] += parts((e['start_time'], e['end_time'], e['speaker_id']) for e in kept) == parts(turns)
res['diarizen_train_sc_vs_official_240501_train'] = dict(tr)
res['per_recording'] = stats
json.dump(res, open(out, 'w'), indent=1)
print({k: v for k, v in res.items() if k != 'per_recording'})
