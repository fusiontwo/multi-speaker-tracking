"""PLLM RSL2019 QA set (SUBSTITUTE LLM system; paper Sec. 4.2 'RSL2019' procedure with our substitutes).

Paper: QA pairs from the RSL train (development) recordings, two single-speaker recordings of 1-5 s concatenated, transcripts by
Gemini Flash 3.0 matched to one of 30 TIMIT phrases with difflib, unmatched data discarded, 512 examples per task, mono = mean of
the channels + 10 dB. Ours: no Gemini -> DiCoW v3.3 (local, CPU, independent of granite) transcribes each pool recording; the 30
phrase texts are the per-phrase-index consensus (mode of the normalised transcripts); each recording is matched to the 30 phrases
with difflib.get_close_matches (cutoff 0.6), unmatched recordings and every scene containing one are discarded.
Truth: azimuth = file-name angle in the recording authors' axes (as the paper-faithful encoder evaluation), elevation = 90 deg
polar (source assumed level with the array - assumption), distance = 1.0 / 1.5 m from the folder. Encoder input RAW (unit full
scale), ReSpeaker MIC1-4 geometry (outputs/phasecoder-paperfaithful-20261202/A/rsl/array-geometry.json).

  phase A (specs-rsl-candidates.jsonl): seeded pool of 360 eligible members (4 channels, 1-5 s), 576 two-recording scenes shared
          by T1/T3/T4 + 576 Task-2 scenes (balanced yes/no), different speakers and positions inside a scene, 5 % drops
  phase B: one streaming pass over the verified archive (read only) -> data/rsl-mono.npz (16 kHz channel mean, int16) and
          spatial tokens emb-rsl.npy / index-rsl.json for every candidate scene
  phase C (after rsl_asr.py): consensus phrases, matching, discards, first 512 surviving scenes per task -> specs-rsl.jsonl
"""
import collections
import difflib
import io
import json
import math
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402

ART = C.ART
RSL_DEV = ART / 'outputs/phasecoder-paperfaithful-20261202/A/rsl/rsl-dev.json'
GEOM = ART / 'outputs/phasecoder-paperfaithful-20261202/A/rsl/array-geometry.json'
TAR = ART / 'data/rsl2019-archive-20261202/RSL2019.tar.gz'
SEED = 2026120204
POOL, N_SHARED, N_T2, PER_TASK = 360, 576, 576, 512
PENDING = '<<PENDING-TRANSCRIPT>>'


def eligible():
    recs = json.loads(RSL_DEV.read_text())['recordings']
    return sorted([r for r in recs if r['channels'] == 4 and 1.0 <= r['samples'] / 48000 <= 5.0], key=lambda r: r['member'])


def src_of(r, start):
    n = math.ceil(r['samples'] / 3)
    return dict(member=r['member'], az=float(r['azimuth_deg']) % 360, polar=90.0, elev=0.0, dist=r['distance_cm'] / 100.0,
                spk=r['speaker'], phrase=r['phrase'], start=start, n=n, text=PENDING, dropped=False)


def scene_from(rng, recs, sid):
    srcs, start = [], 0
    for r in recs:
        s = src_of(r, start)
        start += s['n']
        srcs.append(s)
    if rng.random() < 0.05:
        if len(srcs) == 1 or rng.random() < 0.5:
            srcs[int(rng.integers(len(srcs)))]['dropped'] = True
        else:
            for s in srcs:
                s['dropped'] = True
    return dict(id=sid, sources=srcs, n_samples=start, mics_rel=json.loads(GEOM.read_text())['meters'])


def pick_pair(rng, pool):
    while True:
        a, b = pool[int(rng.integers(len(pool)))], pool[int(rng.integers(len(pool)))]
        if a['speaker'] != b['speaker'] and (a['azimuth_deg'], a['distance_cm']) != (b['azimuth_deg'], b['distance_cm']):
            return [a, b]


def phase_a():
    import pllm_specs as S
    rng = np.random.default_rng(SEED)
    el = eligible()
    pool = [el[i] for i in sorted(rng.choice(len(el), size=POOL, replace=False))]
    scenes = []
    for i in range(N_SHARED):
        sc = scene_from(rng, pick_pair(rng, pool), f'rsl-s{i:04d}')
        sc['qa'] = [S.t13_question(rng, sc, 'T1'), S.t13_question(rng, sc, 'T3'), S.t4_question(rng, sc)]
        scenes.append(sc)
    cats = list(C.PROMPTS['T2']['user'])
    for i in range(N_T2):
        want = i % 2 == 0
        for _ in range(5000):
            cat = cats[int(rng.integers(len(cats)))]
            recs = [pool[int(rng.integers(len(pool)))]] if cat.startswith('Single') else pick_pair(rng, pool)
            sc = scene_from(rng, recs, f'rsl-t2-{i:04d}')
            P = [s for s in sc['sources'] if not s['dropped']]
            thr = None
            if 'distance' in cat and cat.startswith('Single'):
                thr = float(S.T2_DIST_THR[int(rng.integers(len(S.T2_DIST_THR)))])
            elif 'within' in cat or 'outside' in cat:
                thr = float(S.T2_ANGLE_THR[int(rng.integers(len(S.T2_ANGLE_THR)))])
            if S.t2_truth(cat, P, thr) != want:
                continue
            tmpl = C.PROMPTS['T2']['user'][cat][int(rng.integers(len(C.PROMPTS['T2']['user'][cat])))]
            user = tmpl.replace('{distance}', f'{thr:.1f}' if thr is not None else '').replace(
                '{angle}', f'{int(thr)}' if thr is not None else '')
            sc['qa'] = [dict(task='T2', category=cat, threshold=thr, user=user, answer='yes' if want else 'no')]
            scenes.append(sc)
            break
        else:
            raise RuntimeError('T2 sampling failed')
    with open(C.OUT / 'data/specs-rsl-candidates.jsonl', 'w') as f:
        for sc in scenes:
            f.write(json.dumps(sc) + '\n')
    (C.OUT / 'data/rsl-pool.json').write_text(json.dumps([r['member'] for r in pool]))
    print(json.dumps(dict(eligible=len(el), pool=len(pool), scenes=len(scenes),
                          pool_phrases=len({r['phrase'] for r in pool}), pool_speakers=len({r['speaker'] for r in pool}))))


def phase_b():
    import soundfile as sf
    from scipy.signal import resample_poly
    import pllm_render as R
    pool = set(json.loads((C.OUT / 'data/rsl-pool.json').read_text()))
    scenes = [json.loads(l) for l in (C.OUT / 'data/specs-rsl-candidates.jsonl').read_text().splitlines()]
    multi, t0 = {}, time.time()
    with tarfile.open(TAR, 'r|gz') as tf:
        for m in tf:
            if m.name in pool:
                x, fs = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype='int16')
                assert fs == 48000 and x.shape[1] == 4
                multi[m.name] = resample_poly(x.astype(np.float32) / 32768.0, 1, 3, axis=0).astype(np.float32)
                if len(multi) == len(pool):
                    break
    assert len(multi) == len(pool), (len(multi), len(pool))
    print(f'archive pass {time.time() - t0:.0f}s, {len(multi)} recordings', flush=True)
    keys = sorted(multi)
    mono = [np.clip(np.round(multi[k].mean(axis=1) * 32768.0), -32768, 32767).astype(np.int16) for k in keys]
    mp = C.OUT / 'data/rsl-mono.npz'
    if mp.exists():                                  # rerun (GPU embedding): the stored mono must be identical
        z = np.load(mp)
        assert z['keys'].tolist() == keys and np.array_equal(z['data'], np.concatenate(mono)), 'rsl-mono differs'
        print('rsl-mono.npz exists and is identical', flush=True)
    else:
        np.savez_compressed(mp, keys=np.array(keys), lens=np.array([len(x) for x in mono]), data=np.concatenate(mono))
    enc = R.Encoder()
    emb = enc.mic_emb(json.loads(GEOM.read_text())['meters'])
    Ks = [math.ceil(sc['n_samples'] / C.HOP) for sc in scenes]
    offs = np.cumsum([0] + [k + 1 for k in Ks]).tolist()
    E = np.lib.format.open_memmap(C.OUT / 'data/emb-rsl.npy', mode='w+', dtype=np.float16, shape=(offs[-1], 256))
    Q = np.lib.format.open_memmap(C.OUT / 'data/enc-rsl.npy', mode='w+', dtype=np.uint8, shape=(offs[-1], 3))
    index = {}
    W = np.zeros((offs[-1], C.WIN, 4), np.float32)                 # all windows of all scenes (cross-scene batches)
    for i, sc in enumerate(scenes):
        x = np.zeros((sc['n_samples'], 4), np.float32)
        for s in sc['sources']:
            if not s['dropped']:
                y = multi[s['member']][: s['n']]
                x[s['start']: s['start'] + len(y)] = y
        for k in range(Ks[i]):
            seg = x[k * C.HOP: k * C.HOP + C.WIN]
            W[offs[i] + k, :len(seg)] = seg                         # row offs[i] + Ks[i] stays the all-zero window
        index[sc['id']] = dict(offset=offs[i], K=Ks[i], gains=[], peak=float(np.abs(x).max()) if len(x) else 0.0)
    for b in range(0, len(W), R.BATCH):
        e, c = enc.run(W[b:b + R.BATCH], emb)
        assert np.isfinite(e).all()
        E[b:b + len(e)] = e.astype(np.float16)
        Q[b:b + len(e)] = c
        if (b // R.BATCH) % 50 == 0:
            print(f'{time.strftime("%H:%M:%S")} window {b}/{len(W)} {time.time() - t0:.0f}s', flush=True)
    E.flush()
    Q.flush()
    (C.OUT / 'data/index-rsl.json').write_text(json.dumps(index))
    (C.OUT / 'data/render-rsl.json').write_text(json.dumps(dict(scenes=len(scenes), windows=offs[-1], backend=enc.backend,
                                                                 state_digest=enc.digest, state_digest_trackb=enc.digest_ref,
                                                                 seconds=time.time() - t0), indent=1))
    print('phase B done', flush=True)


def phase_c():
    import pllm_specs as S
    asr = json.loads((C.OUT / 'data/rsl-asr-dicow.json').read_text())['transcripts']
    pool = json.loads(RSL_DEV.read_text())['recordings']
    phrase_of = {r['member']: r['phrase'] for r in pool}
    groups = collections.defaultdict(list)
    for m, t in asr.items():
        groups[phrase_of[m]].append(t)
    consensus, agreement = {}, {}
    def wed(a, b):
        prev = list(range(len(b) + 1))
        for i in range(1, len(a) + 1):
            cur = [i] + [0] * len(b)
            for j in range(1, len(b) + 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            prev = cur
        return prev[-1]
    for p, ts in sorted(groups.items()):
        # consensus = word-level medoid: the transcript with the smallest summed word edit distance to the others
        w = [C.norm_text(t).split() for t in ts]
        cost = [sum(wed(w[i], w[j]) for j in range(len(w))) for i in range(len(w))]
        i = min(range(len(ts)), key=lambda k: (cost[k], k))
        consensus[p] = ts[i]
        agreement[p] = sum(C.norm_text(t) == C.norm_text(ts[i]) for t in ts) / len(ts)
    phrases = {C.norm_text(t): p for p, t in consensus.items()}
    ref, matched_other = {}, 0
    for m, t in asr.items():
        hit = difflib.get_close_matches(C.norm_text(t), list(phrases), n=1, cutoff=0.6)
        if hit:
            ref[m] = consensus[phrases[hit[0]]]
            matched_other += int(phrases[hit[0]] != phrase_of[m])
    cands = [json.loads(l) for l in (C.OUT / 'data/specs-rsl-candidates.jsonl').read_text().splitlines()]
    keep, counts = [], collections.Counter()
    for sc in cands:
        if any(s['member'] not in ref for s in sc['sources']):
            continue
        tasks = [q['task'] for q in sc['qa']]
        if all(counts[t] >= PER_TASK for t in tasks):
            continue
        for s in sc['sources']:
            s['text'] = ref[s['member']]
        P = [s for s in sc['sources'] if not s['dropped']]
        qa = []
        for q in sc['qa']:
            if counts[q['task']] >= PER_TASK:
                continue
            if q['task'] == 'T3':
                q['answer'] = C.answer_t3(P)
            elif q['task'] == 'T4':
                q['answer'] = C.answer_t4(None if q['target_source'] is None else sc['sources'][q['target_source']])
            counts[q['task']] += 1
            qa.append(q)
        sc['qa'] = qa
        keep.append(sc)
    with open(C.OUT / 'data/specs-rsl.jsonl', 'w') as f:
        for sc in keep:
            f.write(json.dumps(sc) + '\n')
    rep = dict(consensus=consensus, agreement=agreement, pool=len(asr), matched=len(ref), matched_other_index=matched_other,
               candidates=len(cands), kept_scenes=len(keep), per_task=dict(counts))
    (C.OUT / 'data/rsl-transcripts.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ('consensus', 'agreement')}))
    assert all(counts[t] == PER_TASK for t in ('T1', 'T2', 'T3', 'T4')), counts


if __name__ == '__main__':
    {'a': phase_a, 'b': phase_b, 'c': phase_c}[sys.argv[1]]()
