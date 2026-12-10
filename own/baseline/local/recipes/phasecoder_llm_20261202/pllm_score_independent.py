"""PLLM scorer B - independent re-implementation (no import of pllm_common / pllm_score, no jiwer).

Re-implements the registered definitions from the PROTOCOL.md text: own output parser (key=value scan), own text normaliser,
own word-level Levenshtein, own geometry (circular azimuth difference). Writes eval/score-B-<split>.json and compares every
headline number with score-A (eval/score-A-<split>.json): prints max absolute difference.
"""
import json
import math
import statistics
import string
import sys
from pathlib import Path

ROOT = Path('/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202')
KEEP = set(string.ascii_lowercase + string.digits + "' ")


def normalise(s):
    s = (s or '').lower()
    for ch in ('-', '—', '–'):
        s = s.replace(ch, ' ')
    s = s.replace('’', "'")
    s = ''.join(c if c in KEEP else ' ' for c in s)
    toks = []
    for w in s.split():
        w = w.strip("'")
        if w:
            toks.append(w)
    return toks


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def word_error_rate(ref, hyp):
    r, h = normalise(ref), normalise(hyp)
    if not r:
        return None
    return edit_distance(r, h) / len(r)


def scan(text):
    """Find key=value pairs; a value is a bracketed text (up to ']' or end), 'none', or a number."""
    out = {}
    t = text or ''
    keys = ['transcript', 'azimuth_degrees', 'elevation_degrees', 'distance_meters', 'distance_decimeters']
    i = 0
    low = t.lower()
    while i < len(t):
        hit = None
        for k in keys:
            for idx in ('1', '2'):
                pat = f'{k}_{idx}'
                if low.startswith(pat, i):
                    j = i + len(pat)
                    while j < len(t) and t[j] == ' ':
                        j += 1
                    if j < len(t) and t[j] == '=':
                        hit = (k, int(idx), j + 1)
                        break
            if hit:
                break
        if not hit:
            i += 1
            continue
        k, idx, j = hit
        while j < len(t) and t[j] == ' ':
            j += 1
        name = 'distance_meters' if k.startswith('distance') else k
        val, end = 'BAD', j
        if t.startswith('[', j):
            close = t.find(']', j + 1)
            val = t[j + 1: close if close >= 0 else len(t)].strip()
            end = close + 1 if close >= 0 else len(t)
        elif low.startswith('none', j):
            val, end = None, j + 4
        else:
            m = j
            if m < len(t) and t[m] == '-':
                m += 1
            while m < len(t) and (t[m].isdigit() or t[m] == '.'):
                m += 1
            num = t[j:m]
            try:
                val = float(num)
                end = m
            except ValueError:
                val = 'BAD'
        if val != 'BAD' and (name, idx) not in out:
            out[(name, idx)] = val
        i = max(end, i + 1)
    return out


def angdiff(a, b):
    d = math.fmod(abs(a - b), 360.0)
    return 360.0 - d if d > 180.0 else d


def audible(scene):
    return [s for s in scene['sources'] if not s['dropped']]


def loc(rows, scenes, best=False):
    az, el, di, n_src, exact, n = [], [], [], 0, 0, 0
    for r in rows:
        srcs = audible(scenes[r['id']])
        f = scan(r['prediction'])
        pred = []
        for i in (1, 2):
            a = f.get(('azimuth_degrees', i))
            pred.append((a if isinstance(a, float) else None, f.get(('elevation_degrees', i)), f.get(('distance_meters', i))))
        cands = [(0, 1), (1, 0)] if best else [(0, 1)]
        chosen, chosen_sum = None, None
        for perm in cands:
            e = []
            for k, s in enumerate(srcs):
                p = pred[perm[k]]
                if p[0] is None:
                    continue
                e.append((angdiff(p[0], s['az']), abs(p[1] - s['polar']) if isinstance(p[1], float) else None,
                          abs(p[2] / 10.0 - s['dist']) if isinstance(p[2], float) else None))
            tot = sum(x[0] for x in e)
            if (chosen is None or len(e) > len(chosen) or
                    (len(e) == len(chosen) and tot < chosen_sum - 1e-9)):
                chosen, chosen_sum = e, tot
        for x in chosen:
            az.append(x[0])
            if x[1] is not None:
                el.append(x[1])
            if x[2] is not None:
                di.append(x[2])
        n_src += len(srcs)
        n += 1
        exact += int(sum(p[0] is not None for p in pred) == len(srcs))
    m = lambda v: sum(v) / len(v) if v else None
    return dict(mae_az_deg=m(az), mae_el_deg=m(el), mae_dist_m=m(di), coverage=len(az) / n_src if n_src else None,
                count_accuracy=exact / n if n else None)


def wer_summary(ws):
    kept = [w for w in ws if w <= 3.0]
    return dict(wer_mean_pct=100 * sum(kept) / len(kept) if kept else None,
                wer_median_pct=100 * statistics.median(kept) if kept else None, n=len(ws), filtered_over_3=len(ws) - len(kept))


def t3_hyp(text):
    f = scan(text)
    if not any(k[0] == 'transcript' for k in f):
        return text
    return ' '.join(v for v in (f.get(('transcript', 1)), f.get(('transcript', 2))) if isinstance(v, str))


def t4_hyp(text):
    t = text.strip().strip('`').strip()
    if normalise(t) in ([], ['none']):
        return ''
    if '[' in t:
        rest = t.split('[', 1)[1]
        return rest.split(']', 1)[0]
    return t


def score(rows, scenes):
    tasks = {}
    for r in rows:
        tasks.setdefault(r['task'], []).append(r)
    res = {}
    if 'T1' in tasks:
        res['T1'] = dict(primary=loc(tasks['T1'], scenes), best_assignment=loc(tasks['T1'], scenes, True))
    if 'T2' in tasks:
        good = 0
        for r in tasks['T2']:
            w = normalise(r['prediction'])
            good += int(bool(w) and w[0] == r['reference'])
        res['T2'] = dict(accuracy_pct=100 * good / len(tasks['T2']))
    if 'T3' in tasks:
        ws = []
        for r in tasks['T3']:
            srcs = audible(scenes[r['id']])
            if srcs:
                h = t3_hyp(r['prediction'])
                ref = ' '.join(s['text'] for s in srcs)
                ws.append(word_error_rate(ref, h))
        res['T3'] = dict(wer=wer_summary(ws), primary=loc(tasks['T3'], scenes))
    if 'T4' in tasks:
        ws, good = [], 0
        for r in tasks['T4']:
            sc = scenes[r['id']]
            q = sc['qa'][r['qa']]
            h = t4_hyp(r['prediction'])
            tgt = q.get('target_source')
            if tgt is not None:
                ws.append(word_error_rate(sc['sources'][tgt]['text'], h))
            if not normalise(h):
                good += int(tgt is None)
            else:
                best = None
                for i, s in enumerate(sc['sources']):
                    if s['dropped']:
                        continue
                    w = word_error_rate(s['text'], h)
                    if best is None or w < best[0]:
                        best = (w, i)
                good += int(best is not None and best[1] == tgt)
        res['T4'] = dict(accuracy_pct=100 * good / len(tasks['T4']), wer=wer_summary(ws))
    return res


def flat(d, pre=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + '.'))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[pre + k] = float(v)
    return out


def main():
    split, conds = sys.argv[1], sys.argv[2:]
    scenes = {}
    with open(ROOT / f'data/specs-{split}.jsonl') as f:
        for line in f:
            sc = json.loads(line)
            scenes[sc['id']] = sc
    res = {}
    for c in conds:
        with open(ROOT / f'eval/{c}-{split}.jsonl') as f:
            rows = [json.loads(l) for l in f]
        res[c] = score(rows, scenes)
    (ROOT / f'eval/score-B-{split}.json').write_text(json.dumps(res, indent=1))
    A = json.loads((ROOT / f'eval/score-A-{split}.json').read_text())
    cmp = {}
    for c in conds:
        fa, fb = flat(A[c]), flat(res[c])
        common = sorted(set(fa) & set(fb))
        diffs = {k: abs(fa[k] - fb[k]) for k in common}
        cmp[c] = dict(compared=len(common), max_abs_diff=max(diffs.values()) if diffs else None,
                      over_1e9=[k for k, v in diffs.items() if v > 1e-9])
    (ROOT / f'eval/score-AB-{split}.json').write_text(json.dumps(cmp, indent=1))
    print(json.dumps(cmp, indent=1))


if __name__ == '__main__':
    main()
