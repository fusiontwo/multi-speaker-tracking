"""PLLM controls (registered 2026-12-02 18:58): subset specs + rotated-geometry spatial tokens (SUBSTITUTE LLM reference experiment).

  python pllm_rotate_embed.py specs   (CPU)  data/specs-{testsub,rslsub}.jsonl (original truth) and
                                             data/specs-{testsub,rslsub}-rot90.jsonl (every azimuth + 90 deg, T2 answers recomputed)
  python pllm_rotate_embed.py embed   (GPU)  controls/emb-{test,rsl}-rot90.npy + index: the unmodified PhaseCoder-6M on the SAME
                                             multichannel audio with microphone coordinates rotated by +90 deg about z through the
                                             centroid (= rotating the whole scene); encoder-level class-shift diagnostic.
"""
import io
import json
import math
import multiprocessing as mp
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402

N_SUB = 128
ROT = 90.0
CD = C.OUT / 'controls'


def rot_xy(rel, deg):
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    return (np.asarray(rel, np.float64) @ R.T)


def subset(split, tasks):
    scenes = [json.loads(l) for l in (C.OUT / f'data/specs-{split}.jsonl').read_text().splitlines()]
    out = []
    for t in tasks:
        out += [sc for sc in scenes if sc['qa'][0]['task'] == t or any(q['task'] == t for q in sc['qa'])][:N_SUB] \
            if split == 'test' else []
    if split == 'rsl':
        for t in tasks:
            got = []
            for sc in scenes:
                qs = [q for q in sc['qa'] if q['task'] == t]
                if qs and len(got) < N_SUB:
                    s2 = dict(sc)
                    s2['qa'] = qs
                    s2['id'] = sc['id']
                    got.append(s2)
            out += got
    return out


def cmd_specs():
    import pllm_specs as S
    for split, tasks, tag in (('test', ('T1', 'T2', 'T3', 'T4'), 'testsub'), ('rsl', ('T1', 'T2'), 'rslsub')):
        sub = subset(split, tasks)
        if split == 'rsl':                                 # T1 and T2 of RSL live in different scenes: merge by id
            merged = {}
            for sc in sub:
                if sc['id'] in merged:
                    merged[sc['id']]['qa'] += sc['qa']
                else:
                    merged[sc['id']] = sc
            sub = list(merged.values())
        with open(C.OUT / f'data/specs-{tag}.jsonl', 'w') as f:
            for sc in sub:
                f.write(json.dumps(sc) + '\n')
        rot = []
        for sc in sub:
            r = json.loads(json.dumps(sc))
            for s in r['sources']:
                s['az'] = (s['az'] + ROT) % 360.0
            P = [s for s in r['sources'] if not s['dropped']]
            qa = []
            for q in r['qa']:
                if q['task'] == 'T4':
                    continue                               # T4 excluded from the rotation control (registered)
                if q['task'] == 'T2':
                    q['answer'] = 'yes' if S.t2_truth(q['category'], P, q.get('threshold')) else 'no'
                elif q['task'] == 'T1':
                    q['answer'] = C.answer_t1(P)
                elif q['task'] == 'T3':
                    q['answer'] = C.answer_t3(P)
                qa.append(q)
            r['qa'] = qa
            if qa:
                rot.append(r)
        with open(C.OUT / f'data/specs-{tag}-rot90.jsonl', 'w') as f:
            for sc in rot:
                f.write(json.dumps(sc) + '\n')
        n = {t: sum(1 for sc in sub for q in sc['qa'] if q['task'] == t) for t in ('T1', 'T2', 'T3', 'T4')}
        flips = sum(1 for a, b in zip([q for sc in sub for q in sc['qa'] if q['task'] == 'T2'],
                                      [q for sc in rot for q in sc['qa'] if q['task'] == 'T2']) if a['answer'] != b['answer'])
        print(json.dumps(dict(tag=tag, scenes=len(sub), examples=n, rot_scenes=len(rot), t2_answers_changed_by_rotation=flips)))


def _render(args):
    import pllm_render as R
    return R.render(*args)


def cmd_embed():
    import pllm_render as R
    CD.mkdir(exist_ok=True)
    pool = mp.get_context('fork').Pool(4)
    enc = R.Encoder()
    report = {'backend': enc.backend, 'state_digest': enc.digest, 'state_digest_trackb': enc.digest_ref, 'rotation_deg': ROT}
    # ---------------- synthetic: same render as the stored test tokens, rotated mic coordinates for the encoder only
    sub = [json.loads(l) for l in (C.OUT / 'data/specs-testsub-rot90.jsonl').read_text().splitlines()]
    orig_index = json.loads((C.OUT / 'data/index-test.json').read_text())
    Q0 = np.load(C.OUT / 'data/enc-test.npy', mmap_mode='r')
    lines = {json.loads(l)['id']: l for l in (C.OUT / 'data/specs-test.jsonl').read_text().splitlines()}
    Ks = [math.ceil(sc['n_samples'] / C.HOP) for sc in sub]
    offs = np.cumsum([0] + [k + 1 for k in Ks]).tolist()
    E = np.zeros((offs[-1], 256), np.float16)
    Q = np.zeros((offs[-1], 3), np.uint8)
    index, shift, t0 = {}, [], time.time()
    for i, (out, x) in enumerate(pool.imap(_render, [(lines[sc['id']], False) for sc in sub], chunksize=2)):
        sc = sub[i]
        W = np.concatenate([R.windows(x), np.zeros((1, C.WIN, 8), np.float32)])
        emb = enc.mic_emb(rot_xy(sc['mics_rel'], ROT))
        es, cs = [], []
        for b in range(0, len(W), R.BATCH):
            e, c = enc.run(W[b:b + R.BATCH], emb)
            es.append(e)
            cs.append(c)
        E[offs[i]:offs[i + 1]] = np.concatenate(es).astype(np.float16)
        Q[offs[i]:offs[i + 1]] = np.concatenate(cs)
        index[sc['id']] = dict(offset=offs[i], K=Ks[i])
        o = orig_index[sc['id']]
        a0 = np.asarray(Q0[o['offset']:o['offset'] + o['K'], 0]).astype(int)
        a1 = Q[offs[i]:offs[i] + Ks[i], 0].astype(int)
        det = (a0 != 37) & (a1 != 37)
        d = ((a1[det] - a0[det]) % 36)
        shift += list(d)
    pool.close()
    np.save(CD / 'emb-test-rot90.npy', E)
    (CD / 'index-test-rot90.json').write_text(json.dumps(index))
    shift = np.array(shift)
    report['synthetic'] = dict(scenes=len(sub), windows=int(offs[-1]), sec=time.time() - t0,
                               detected_windows_both=int(len(shift)),
                               share_class_shift_9_pm1=float(np.mean((shift >= 8) & (shift <= 10))) if len(shift) else None,
                               share_class_shift_0=float(np.mean(shift == 0)) if len(shift) else None)
    print(json.dumps(report['synthetic']), flush=True)
    # ---------------- RSL: same archive audio, rotated ReSpeaker geometry
    import soundfile as sf
    from scipy.signal import resample_poly
    sub = [json.loads(l) for l in (C.OUT / 'data/specs-rslsub-rot90.jsonl').read_text().splitlines()]
    need = {s['member'] for sc in sub for s in sc['sources']}
    multi, t0 = {}, time.time()
    with tarfile.open(C.ART / 'data/rsl2019-archive-20261202/RSL2019.tar.gz', 'r|gz') as tf:
        for m in tf:
            if m.name in need:
                x, fs = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype='int16')
                multi[m.name] = resample_poly(x.astype(np.float32) / 32768.0, 1, 3, axis=0).astype(np.float32)
                if len(multi) == len(need):
                    break
    geom = json.loads((C.ART / 'outputs/phasecoder-paperfaithful-20261202/A/rsl/array-geometry.json').read_text())['meters']
    emb = enc.mic_emb(rot_xy(geom, ROT))
    orig_index = json.loads((C.OUT / 'data/index-rsl.json').read_text())
    Q0 = np.load(C.OUT / 'data/enc-rsl.npy', mmap_mode='r')
    Ks = [math.ceil(sc['n_samples'] / C.HOP) for sc in sub]
    offs = np.cumsum([0] + [k + 1 for k in Ks]).tolist()
    W = np.zeros((offs[-1], C.WIN, 4), np.float32)
    index = {}
    for i, sc in enumerate(sub):
        x = np.zeros((sc['n_samples'], 4), np.float32)
        for s in sc['sources']:
            if not s['dropped']:
                y = multi[s['member']][: s['n']]
                x[s['start']: s['start'] + len(y)] = y
        for k in range(Ks[i]):
            seg = x[k * C.HOP: k * C.HOP + C.WIN]
            W[offs[i] + k, :len(seg)] = seg
        index[sc['id']] = dict(offset=offs[i], K=Ks[i])
    E = np.zeros((offs[-1], 256), np.float16)
    Q = np.zeros((offs[-1], 3), np.uint8)
    for b in range(0, len(W), R.BATCH):
        e, c = enc.run(W[b:b + R.BATCH], emb)
        E[b:b + len(e)] = e.astype(np.float16)
        Q[b:b + len(e)] = c
    np.save(CD / 'emb-rsl-rot90.npy', E)
    (CD / 'index-rsl-rot90.json').write_text(json.dumps(index))
    shift = []
    for i, sc in enumerate(sub):
        o = orig_index[sc['id']]
        a0 = np.asarray(Q0[o['offset']:o['offset'] + o['K'], 0]).astype(int)
        a1 = Q[offs[i]:offs[i] + Ks[i], 0].astype(int)
        det = (a0 != 37) & (a1 != 37)
        shift += list((a1[det] - a0[det]) % 36)
    shift = np.array(shift)
    report['rsl'] = dict(scenes=len(sub), windows=int(offs[-1]), sec=time.time() - t0, detected_windows_both=int(len(shift)),
                         share_class_shift_9_pm1=float(np.mean((shift >= 8) & (shift <= 10))) if len(shift) else None,
                         share_class_shift_0=float(np.mean(shift == 0)) if len(shift) else None)
    print(json.dumps(report['rsl']), flush=True)
    (CD / 'rotate-embed-report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    {'specs': cmd_specs, 'embed': cmd_embed}[sys.argv[1]]()
