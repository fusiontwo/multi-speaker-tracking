"""PLLM scene + QA specifications (SUBSTITUTE LLM system; data procedure of arXiv v2 Sec. 3.3, our distributions).

Writes data/specs-<split>.jsonl (one scene per line, with its QA example(s)). Deterministic: one numpy Generator per split.
Splits: train (LibriSpeech train-clean-100), val (dev-clean), test (test-clean; held-out speakers, generated before training).
Run: env/phasecoder-gpu/bin/python -I -B pllm_specs.py
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402

SEEDS = {'train': 2026120201, 'val': 2026120202, 'test': 2026120203}
PC_FILE = {'train': 'train-clean-100.json', 'val': 'dev-clean.json', 'test': 'test-clean.json'}
# scene counts: train shares each 2-speaker scene between T1, T3 and T4 (disk budget); T2 has its own scenes
PLAN = {'train': dict(shared=3000, T2=2400), 'val': dict(T1=32, T2=32, T3=32, T4=32),
        'test': dict(T1=512, T2=512, T3=512, T4=512)}
P_DROP = 0.05
T2_DIST_THR = [0.5 * i for i in range(1, 12)]          # 0.5 .. 5.5 m (ours)
T2_ANGLE_THR = [20, 30, 45, 60, 90, 120]                 # degrees (ours; paper example 60)
T4_P_NONE_SPECIFIC = 0.2                                  # share of "specific" questions aimed at an empty location (ours)


def load_pool(split):
    rows = []
    for line in (C.PC_DIR / PC_FILE[split]).read_text().splitlines():
        r = json.loads(line)
        if 1.0 <= r['duration'] <= 15.0:                  # paper: clips longer than 15 s removed; ours: >= 1 s
            spk = r['audio_filepath'].split('/')[1]
            rows.append(dict(path=r['audio_filepath'], dur=r['duration'], text=r['text'], spk=spk))
    by = collections.defaultdict(list)
    for r in rows:
        by[r['spk']].append(r)
    return by


def sample_room(rng):
    import pyroomacoustics as pra
    while True:
        L = np.array([rng.uniform(3, 10.5), rng.uniform(3, 10.5), rng.uniform(2.5, 5.0)])
        rt60 = float(np.clip(rng.gamma(4.0, 0.47 / 4.0), 0.08, 1.42))
        try:
            e_abs, max_order = pra.inverse_sabine(rt60, L)
        except ValueError:
            continue
        return L, rt60, float(e_abs), int(max_order)


def sample_array(rng, L):
    D = rng.uniform(0.07, 0.18)                           # encoder paper: mics within a 7-18 cm diameter sphere
    while True:
        pts = []
        while len(pts) < 8:
            p = rng.uniform(-D / 2, D / 2, 3)
            if np.linalg.norm(p) <= D / 2:
                pts.append(p)
        pts = np.array(pts)
        dmin = min(np.linalg.norm(pts[i] - pts[j]) for i in range(8) for j in range(i + 1, 8))
        if dmin >= 0.01:
            break
    pts -= pts.mean(axis=0)
    c = np.array([rng.uniform(0.5, L[0] - 0.5), rng.uniform(0.5, L[1] - 0.5), rng.uniform(0.5, L[2] - 0.5)])
    return c, pts, float(D)


def sample_source(rng, L, c):
    while True:
        s = np.array([rng.uniform(0.3, L[i] - 0.3) for i in range(3)])
        d = float(np.linalg.norm(s - c))
        if 0.3 <= d <= 6.0:
            v = s - c
            az = float(np.degrees(np.arctan2(v[1], v[0])) % 360.0)
            el = float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))))
            return dict(pos=s.tolist(), az=az, polar=90.0 - el, elev=el, dist=d)


def sample_scene(rng, pool, n_spk, sid):
    L, rt60, e_abs, max_order = sample_room(rng)
    c, rel, D = sample_array(rng, L)
    spks = rng.choice(sorted(pool), size=n_spk, replace=False)
    srcs, start = [], 0
    for k in range(n_spk):
        u = pool[spks[k]][int(rng.integers(len(pool[spks[k]])))]
        src = sample_source(rng, L, c)
        n = int(round(u['dur'] * C.FS))
        src.update(utt=u['path'], text=u['text'], spk=str(spks[k]), start=start, n=n)
        start += n
        srcs.append(src)
    dropped = []
    if rng.random() < P_DROP:
        if n_spk == 1 or rng.random() < 0.5:
            dropped = list(range(n_spk)) if n_spk == 1 else [int(rng.integers(n_spk))]
        else:
            dropped = list(range(n_spk))
    for k, s in enumerate(srcs):
        s['dropped'] = k in dropped
    return dict(id=sid, room=L.tolist(), rt60=rt60, e_abs=e_abs, max_order=max_order, array_center=c.tolist(),
                mics_rel=rel.tolist(), array_diameter=D, sources=srcs, n_samples=start)


def present(scene):
    return [s for s in scene['sources'] if not s['dropped']]


# --------------------------------------------------------------------------------------------------- Task 2 truth
def t2_truth(cat, P, thr):
    if cat.startswith('Single'):
        if len(P) != 1:
            return False
        a, d = P[0]['az'], P[0]['dist']
        if cat == 'Single speaker distance further':
            return d > thr
        if cat == 'Single speaker distance closer':
            return d < thr
        return {'Single speaker azimuth left': C.is_left, 'Single speaker azimuth right': C.is_right,
                'Single speaker azimuth front': C.is_front, 'Single speaker azimuth back': C.is_back}[cat](a)
    if len(P) != 2:
        return False
    d1, d2, sep = P[0]['dist'], P[1]['dist'], C.circ_diff(P[0]['az'], P[1]['az'])
    if cat == 'Multi speaker distance closer':
        return d1 < d2
    if cat == 'Multi speaker distance further':
        return d1 > d2
    if cat == 'Multi speaker azimuth within':
        return sep < thr
    if cat == 'Multi speaker azimuth outside':
        return sep > thr
    raise KeyError(cat)


def t2_question(rng, sc, cat, want_yes):
    thr = None
    if 'distance' in cat and cat.startswith('Single'):
        thr = float(T2_DIST_THR[int(rng.integers(len(T2_DIST_THR)))])
    elif 'within' in cat or 'outside' in cat:
        thr = float(T2_ANGLE_THR[int(rng.integers(len(T2_ANGLE_THR)))])
    if t2_truth(cat, present(sc), thr) != want_yes:
        return None
    prompts = C.PROMPTS['T2']['user'][cat]
    tmpl = prompts[int(rng.integers(len(prompts)))]
    user = tmpl.replace('{distance}', f'{thr:.1f}' if thr is not None else '').replace(
        '{angle}', f'{int(thr)}' if thr is not None else '')
    return dict(task='T2', category=cat, threshold=thr, user=user, answer='yes' if want_yes else 'no')


def make_t2(rng, pool, sid, want_yes):
    cats = list(C.PROMPTS['T2']['user'])
    for _ in range(1000):
        cat = cats[int(rng.integers(len(cats)))]
        n_spk = 1 if cat.startswith('Single') else 2
        sc = sample_scene(rng, pool, n_spk, sid)
        question = t2_question(rng, sc, cat, want_yes)
        if question is not None:
            sc['qa'] = [question]
            return sc
    raise RuntimeError('T2 sampling failed')


# --------------------------------------------------------------------------------------------------- Task 4 target
def t4_question(rng, sc):
    P = present(sc)
    cats = list(C.PROMPTS['T4']['user'])
    for _ in range(200):
        cat = cats[int(rng.integers(len(cats)))]
        tmpl = C.PROMPTS['T4']['user'][cat][int(rng.integers(len(C.PROMPTS['T4']['user'][cat])))]
        target, fill = None, {}
        if cat == 'Specific location':
            if P and rng.random() >= T4_P_NONE_SPECIFIC:
                target = P[int(rng.integers(len(P)))]
                az, dm = C.snap_az(target['az']), C.snap_dist_dm(target['dist'])
                if len(C.location_matches(sc['sources'], az, dm)) != 1:
                    continue
            else:
                az = int(rng.integers(36)) * 10
                if any(C.circ_diff(az, s['az']) < 90 for s in P):
                    continue
                dm = C.DIST_DM[int(rng.integers(12))]
            fill = dict(azimuth=str(az), distance=f'{int(dm) / 10:.1f}')
        elif cat == 'Specific distance':
            if P and rng.random() >= T4_P_NONE_SPECIFIC:
                target = P[int(rng.integers(len(P)))]
                if len(P) == 2 and C.snap_dist_dm(P[0]['dist']) == C.snap_dist_dm(P[1]['dist']):
                    continue
                dm = C.snap_dist_dm(target['dist'])
            else:
                dm = C.DIST_DM[int(rng.integers(12))]
                if any(abs(int(dm) / 10 - s['dist']) < 1.5 for s in P):
                    continue
            fill = dict(distance=f'{int(dm) / 10:.1f}')
        elif cat.startswith('Area'):
            f = {'Area left': C.is_left, 'Area right': C.is_right, 'Area front': C.is_front, 'Area back': C.is_back}[cat]
            inside = [s for s in P if f(s['az'])]
            if len(inside) > 1:
                continue
            target = inside[0] if inside else None
        elif cat.startswith('Distance comparison'):
            if len(P) == 2:
                if P[0]['dist'] == P[1]['dist']:
                    continue
                near, far = sorted(P, key=lambda s: s['dist'])
                target = near if cat.endswith('closer') else far
        elif cat.startswith('Azimuth comparison'):
            if len(P) == 2:
                l0, l1 = C.leftness(P[0]['az']), C.leftness(P[1]['az'])
                if l0 == l1:
                    continue
                more_left = P[0] if l0 > l1 else P[1]
                target = more_left if cat.endswith('left') else (P[1] if more_left is P[0] else P[0])
        user = tmpl
        for k, v in fill.items():
            user = user.replace('{' + k + '}', v)
        tidx = None if target is None else [i for i, s in enumerate(sc['sources']) if s is target][0]
        return dict(task='T4', category=cat, user=user, answer=C.answer_t4(target), target_source=tidx)
    raise RuntimeError('T4 sampling failed')


def t13_question(rng, sc, task):
    P = present(sc)
    users = C.PROMPTS[task]['user']['all']
    user = users[int(rng.integers(len(users)))]
    ans = C.answer_t1(P) if task == 'T1' else C.answer_t3(P)
    return dict(task=task, category='all', user=user, answer=ans)


def build(split):
    rng = np.random.default_rng(SEEDS[split])
    pool = load_pool(split)
    plan = PLAN[split]
    scenes = []
    if split == 'train':
        for i in range(plan['shared']):
            sc = sample_scene(rng, pool, 2, f'train-s{i:05d}')
            sc['qa'] = [t13_question(rng, sc, 'T1'), t13_question(rng, sc, 'T3'), t4_question(rng, sc)]
            scenes.append(sc)
        for i in range(plan['T2']):
            scenes.append(make_t2(rng, pool, f'train-t2-{i:05d}', want_yes=(i % 2 == 0)))
    else:
        for task in ('T1', 'T2', 'T3', 'T4'):
            for i in range(plan[task]):
                sid = f'{split}-{task.lower()}-{i:04d}'
                if task == 'T2':
                    scenes.append(make_t2(rng, pool, sid, want_yes=(i % 2 == 0)))
                    continue
                sc = sample_scene(rng, pool, 2, sid)
                sc['qa'] = [t13_question(rng, sc, task) if task in ('T1', 'T3') else t4_question(rng, sc)]
                scenes.append(sc)
    path = C.OUT / f'data/specs-{split}.jsonl'
    with open(path, 'w') as f:
        for sc in scenes:
            f.write(json.dumps(sc) + '\n')
    spk = sorted({s['spk'] for sc in scenes for s in sc['sources']})
    stats = dict(split=split, seed=SEEDS[split], scenes=len(scenes), qa=sum(len(sc['qa']) for sc in scenes),
                 speakers=len(spk), pool_speakers=len(pool), pool_utts=sum(len(v) for v in pool.values()),
                 mean_scene_s=float(np.mean([sc['n_samples'] for sc in scenes]) / C.FS),
                 n_present=dict(collections.Counter(len(present(sc)) for sc in scenes)),
                 answers=dict(collections.Counter(q['task'] + ':' + (q['answer'] if q['task'] == 'T2' else
                                                  ('none' if q['answer'] == 'none' else 'speaker')) for sc in scenes
                                                  for q in sc['qa'] if q['task'] in ('T2', 'T4'))),
                 t2_categories=dict(collections.Counter(q['category'] for sc in scenes for q in sc['qa'] if q['task'] == 'T2')),
                 t4_categories=dict(collections.Counter(q['category'] for sc in scenes for q in sc['qa'] if q['task'] == 'T4')),
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return stats, set(spk), {s['utt'] for sc in scenes for s in sc['sources']}


def main():
    allstats, spk, utt = {}, {}, {}
    for split in ('test', 'val', 'train'):
        allstats[split], spk[split], utt[split] = build(split)
        print(json.dumps(allstats[split]), flush=True)
    assert not (spk['train'] & spk['test']) and not (spk['train'] & spk['val']) and not (spk['val'] & spk['test'])
    assert not (utt['train'] & utt['test'])
    allstats['disjoint_speakers_train_val_test'] = True
    (C.OUT / 'data/specs-stats.json').write_text(json.dumps(allstats, indent=1))


if __name__ == '__main__':
    main()
