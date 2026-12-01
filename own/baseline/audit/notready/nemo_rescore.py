#!/usr/bin/env python3
"""Independent re-scoring of stored Nemotron runs (auditor's own code; does not import NeMo).

Protocol re-implemented from the official path (read, not imported):
  e2e_diarize_speech.py -> convert_pred_mat_to_segments -> timestamps_to_supervisions (UEM = [offset, offset+duration],
  hypothesis clipped at offset+duration) -> der.score_labels (collar, ignore_overlap from command.json) ->
  md_eval.evaluate (NIST md-eval-22 semantics: per elementary segment nref/nsys distinct active speakers, optimal 1:1 map
  maximising overlap inside the UEM, miss/FA/confusion summed over files, DER = sum errors / sum scored speaker time).
  Speaker counts: distinct speakers with a segment overlapping (offset, offset+duration) (der._count_speakers_in_manifest_region).
Times are converted to exact integers (1 unit = 1/16000 s) so no float drift. RTTM times are parsed as decimals and rounded
to 3 decimals like speaker_utils.convert_rttm_line(round_digits=3).

Usage: python3 nemo_rescore.py OUT.json RUN_DIR [RUN_DIR ...]
"""
import json
import sys
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

SR = 16000


def to_units(text):
    """decimal seconds string -> integer 1/16000 s after rounding to 1 ms (exact for <=3-decimal inputs)."""
    d = Decimal(text)
    ms = (d * 1000).quantize(Decimal(1), rounding=ROUND_HALF_EVEN)
    exact = (d * 1000) == ms
    return int(ms) * (SR // 1000), exact


def parse_rttm(path):
    segs, ids, inexact, lines = [], set(), 0, 0
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            lines += 1
            if p[0] != 'SPEAKER':
                raise ValueError(f'{path}: non-SPEAKER line {line!r}')
            ids.add(p[1])
            st, e1 = to_units(p[3])
            du, e2 = to_units(p[4])
            inexact += (not e1) + (not e2)
            segs.append((st, st + du, p[7]))
    return segs, ids, inexact, lines


def best_assignment(overlap, refs, hyps):
    """exact maximum-weight one-to-one matching by DP over subsets of hypothesis speakers."""
    hyps = list(hyps)
    nh = len(hyps)
    if nh > 16:
        raise ValueError('too many hypothesis speakers for subset DP')
    dp = {0: 0}
    for r in refs:
        new = {}
        for mask, val in dp.items():
            # leave r unmatched
            if new.get(mask, -1) < val:
                new[mask] = val
            for j, h in enumerate(hyps):
                if mask >> j & 1:
                    continue
                w = overlap.get((r, h), 0)
                if w <= 0:
                    continue
                m2 = mask | (1 << j)
                v2 = val + w
                if new.get(m2, -1) < v2:
                    new[m2] = v2
        dp = new
    return max(dp.values()) if dp else 0


def score_file(ref, hyp, ub, ue, collar_units=0, ignore_overlap=False):
    if collar_units != 0 or ignore_overlap:
        raise NotImplementedError('only collar 0, overlap scored is implemented (all audited runs)')
    deltas = {}
    for kind, segs in (('R', ref), ('S', hyp)):
        for s, e, k in segs:
            if e <= s:
                continue
            s2, e2 = max(s, ub), min(e, ue)
            if e2 <= s2:
                continue
            deltas.setdefault(s2, []).append((kind, k, +1))
            deltas.setdefault(e2, []).append((kind, k, -1))
    times = sorted(set(deltas) | {ub, ue})
    active = {'R': {}, 'S': {}}
    scored = miss = fa = minsum = 0
    overlap = {}
    for i, t in enumerate(times):
        for kind, k, d in deltas.get(t, ()):
            c = active[kind].get(k, 0) + d
            if c:
                active[kind][k] = c
            else:
                del active[kind][k]
        if i + 1 == len(times):
            break
        t2 = times[i + 1]
        if t < ub or t2 > ue:
            continue
        dur = t2 - t
        rs, ss = active['R'], active['S']
        nr, ns = len(rs), len(ss)
        scored += nr * dur
        miss += max(nr - ns, 0) * dur
        fa += max(ns - nr, 0) * dur
        minsum += min(nr, ns) * dur
        if nr and ns:
            for r in rs:
                for s in ss:
                    overlap[(r, s)] = overlap.get((r, s), 0) + dur
    refs = sorted({k for (_, _, k) in ref})
    hyps = sorted({k for (_, _, k) in hyp})
    matched = best_assignment(overlap, refs, hyps)
    conf = minsum - matched
    return dict(scored=scored, miss=miss, fa=fa, conf=conf)


def count_speakers(segs, ub, ue):
    return len({k for s, e, k in segs if e > ub and s < ue})


def rescore(run):
    run = Path(run)
    cmd = json.loads((run / 'command.json').read_text())
    kv = dict(a.split('=', 1) for a in cmd[2:] if '=' in a)
    collar = float(kv.get('collar', '0.25'))  # script default 0.25 when not passed
    ignore_overlap = kv.get('ignore_overlap', 'false').lower() == 'true'
    rows = [json.loads(l) for l in (run / 'audio.jsonl').read_text().splitlines() if l.strip()]
    uids = [Path(r['audio_filepath']).stem for r in rows]
    assert len(uids) == len(set(uids)), 'duplicate recording ids'
    rttm_files = sorted(p.stem for p in (run / 'rttm').glob('*.rttm'))
    tot = dict(scored=0, miss=0, fa=0, conf=0)
    per = {}
    correct = abserr = 0
    problems = []
    for r, uid in zip(rows, uids):
        off_u, ex1 = to_units(repr(float(r['offset'])))
        dur_exact = Decimal(repr(float(r['duration']))) * SR
        if dur_exact != dur_exact.to_integral_value():
            problems.append(f'{uid}: duration*16000 not integral ({dur_exact})')
        ub = off_u
        ue = off_u + int(dur_exact.to_integral_value(rounding=ROUND_HALF_EVEN))
        ref, ref_ids, ref_inexact, nref_lines = parse_rttm(r['rttm_filepath'])
        hyp_path = run / 'rttm' / f'{uid}.rttm'
        hyp, hyp_ids, hyp_inexact, nhyp_lines = parse_rttm(hyp_path)
        if ref_ids - {uid}:
            problems.append(f'{uid}: reference RTTM ids {sorted(ref_ids)}')
        if hyp_ids - {uid}:
            problems.append(f'{uid}: hypothesis RTTM ids {sorted(hyp_ids)}')
        # hypothesis clipped at audio end (make_diar_annotation(audio_end=...))
        hyp_c = [(s, min(e, ue), k) for s, e, k in hyp if min(e, ue) > s]
        st = score_file(ref, hyp_c, ub, ue, collar_units=round(collar * SR), ignore_overlap=ignore_overlap)
        for k in tot:
            tot[k] += st[k]
        nr = count_speakers(ref, ub, ue)
        nh = count_speakers(hyp_c, ub, ue)
        correct += nr == nh
        abserr += abs(nr - nh)
        ref_end = max(e for _, e, _ in ref)
        per[uid] = dict(der=100 * (st['miss'] + st['fa'] + st['conf']) / st['scored'], n_ref=nr, n_hyp=nh,
                        ref_lines=nref_lines, hyp_lines=nhyp_lines, ref_outside_uem_s=max(0, ref_end - ue) / SR,
                        uem_end_s=ue / SR, ref_inexact=ref_inexact, hyp_inexact=hyp_inexact)
    n = len(rows)
    der = 100 * (tot['miss'] + tot['fa'] + tot['conf']) / tot['scored']
    out = dict(run=str(run), recordings=n, rttm_files=len(rttm_files), rttm_match=sorted(uids) == rttm_files,
               collar=collar, ignore_overlap=ignore_overlap,
               DER_percent=der, miss_percent=100 * tot['miss'] / tot['scored'], false_alarm_percent=100 * tot['fa'] / tot['scored'],
               confusion_percent=100 * tot['conf'] / tot['scored'], SCA_percent=100 * correct / n, speaker_count_MAE=abserr / n,
               scored_speaker_s=tot['scored'] / SR, problems=problems, per_recording=per)
    sj = run / 'score.json'
    if sj.is_file():
        s = json.loads(sj.read_text())
        out['score_json'] = s
        out['diff_vs_score_json'] = {k: out[k] - s[k] for k in ('DER_percent', 'SCA_percent', 'speaker_count_MAE') if k in s}
    return out


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    results = [rescore(r) for r in sys.argv[2:]]
    dest.write_text(json.dumps(results, indent=1) + '\n')
    for o in results:
        d = o.get('diff_vs_score_json', {})
        print(f"{Path(o['run']).name:42s} n={o['recordings']:3d} rttm_ok={o['rttm_match']} collar={o['collar']} ovl={o['ignore_overlap']} "
              f"DER={o['DER_percent']:.6f} SCA={o['SCA_percent']:.4f} MAE={o['speaker_count_MAE']:.6f} "
              f"dDER={d.get('DER_percent', float('nan')):+.2e} dSCA={d.get('SCA_percent', float('nan')):+.2e} "
              f"dMAE={d.get('speaker_count_MAE', float('nan')):+.2e} problems={len(o['problems'])}")
