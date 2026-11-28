#!/usr/bin/env python3
"""Regenerate the NOTSOFAR-1 eval_small SC diarization reference with chime-utils' CHiME-8 normalization
(re-audit). Loads chime_utils/text_norm/whisper_like as a package from the source tree without importing
chime_utils/__init__ (which needs jiwer/lhotse). Run with python -B -I.
Compares with the scored reference RTTM turn by turn (session, speaker, start, duration at 2 decimals).
Usage: nsf_ref_regen.py <chime-utils src> <MTG dir> <scored rttm> <out json>
"""
import sys, os, json, glob, importlib.util, types
from collections import defaultdict, Counter

src, mtg_dir, scored, out = sys.argv[1:5]
pkg_dir = os.path.join(src, 'chime_utils/text_norm/whisper_like')
spec = importlib.util.spec_from_file_location('wl', os.path.join(pkg_dir, '__init__.py'),
                                              submodule_search_locations=[pkg_dir])
wl = importlib.util.module_from_spec(spec); sys.modules['wl'] = wl; spec.loader.exec_module(wl)
norm = wl.EnglishTextNormalizer()

# scored reference
ref = defaultdict(list)
for line in open(scored):
    p = line.split()
    if p and p[0] == 'SPEAKER':
        ref[p[1]].append((p[7], round(float(p[3]), 2), round(float(p[4]), 2)))
sessions = sorted(ref)
meet_of = {s: s.split('_sc_')[0] for s in sessions}

res = dict(sessions=len(sessions), meetings=len(set(meet_of.values())), per_session={})
raw_speech = 0.0; norm_speech = 0.0
allsame = True
for s in sessions:
    m = meet_of[s]
    tr = json.load(open(os.path.join(mtg_dir, m, 'gt_transcription.json')))
    kept = []; raw = []
    for e in tr:
        st = float(e['start_time']); et = float(e['end_time'])
        raw.append((e['speaker_id'], st, et))
        if len(norm(e['text'])) == 0:
            continue
        kept.append((e['speaker_id'], st, et))
    raw_speech += sum(et - st for _, st, et in raw); norm_speech += sum(et - st for _, st, et in kept)
    # compare multiset of (start, dur) rounded to 2 decimals, and speaker partition
    gen = Counter((round(st, 2), round(et - st, 2)) for _, st, et in kept)
    got = Counter((st, d) for _, st, d in ref[s])
    same_times = gen == got
    # speaker partition: map generated speaker ids to reference names via co-occurrence
    gmap = defaultdict(Counter)
    rk = defaultdict(list)
    for spk, st, d in ref[s]:
        rk[(st, d)].append(spk)
    for spk, st, et in kept:
        k = (round(st, 2), round(et - st, 2))
        for r in rk.get(k, []):
            gmap[spk][r] += 1
    partition_ok = all(len(c) == 1 for c in gmap.values()) and len({list(c)[0] for c in gmap.values()}) == len(gmap)
    res['per_session'][s] = dict(raw_turns=len(raw), kept_turns=len(kept), ref_turns=len(ref[s]), times_equal=same_times,
                                 speaker_partition_equal=partition_ok)
    allsame &= same_times and partition_ok
res['all_equal'] = allsame
res['turns_ref'] = sum(len(v) for v in ref.values())
res['raw_speech_s_over_sessions'] = raw_speech; res['normalized_speech_s_over_sessions'] = norm_speech
json.dump(res, open(out, 'w'), indent=1)
bad = [s for s, v in res['per_session'].items() if not (v['times_equal'] and v['speaker_partition_equal'])]
print(json.dumps(dict(sessions=res['sessions'], meetings=res['meetings'], all_equal=allsame, bad=bad[:10], nbad=len(bad),
                      turns_ref=res['turns_ref'], raw_speech=raw_speech, normalized_speech=norm_speech)))
