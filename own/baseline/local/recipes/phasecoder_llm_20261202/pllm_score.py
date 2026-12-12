"""PLLM scorer A (SUBSTITUTE LLM). Metric definitions as registered in PROTOCOL.md (PLLM registration):

Task 1 / Task 3 localization: slots _1/_2 matched to the chronological sources (the format's definition; PRIMARY); MAE over
  slots where a source exists AND the output has a number: azimuth circular |error| (deg), elevation |pred - true polar angle|
  (deg; 090 = horizontal), distance |pred_dm / 10 - true m|. Coverage = such slots / slots with a source. SECONDARY: the slot
  assignment that matches the available numeric azimuths and minimises their summed error (nearest-source reading of Sec. 4.1).
  Source-count / no-source handling: predicted count = slots with a number; exact-count accuracy; all-none rate on 0-speaker
  scenes; misses and false alarms per slot.
Task 2: accuracy = first word of the output (lower case, punctuation stripped) equals the reference yes/no; anything else wrong.
Task 3 WER: examples with >= 1 audible speaker; hypothesis = predicted transcript_1 + transcript_2 (non-none, in order), or the
  whole output when it has no transcript_ field; reference = the audible LibriSpeech-PC transcripts in order; normalisation
  pllm_common.norm_text; WER > 3.0 filtered out (counted), mean and median of the rest (%).
Task 4: WER on examples whose target is a speaker (hypothesis = first [...] content, '' for none, else the whole output),
  filtered > 3.0, mean / median; accuracy (ours) = attributed outcome equals the target, where the outcome is 'none' when the
  normalised output is empty or 'none', otherwise the audible source whose transcript gives the lowest WER (ties: earlier).
  A nonempty transcript on a completely silent scene is incorrect.
"""
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402


def wer(ref, hyp):
    import jiwer
    r, h = C.norm_text(ref), C.norm_text(hyp)
    if not r:
        return None
    if not h:
        return 1.0
    return float(jiwer.wer(r, h))


def present(sc):
    return [s for s in sc['sources'] if not s['dropped']]


def loc_errors(pred, P, permute=False):
    slots = [(pred.get(('azimuth_degrees', i)), pred.get(('elevation_degrees', i)), pred.get(('distance_meters', i)))
             for i in (1, 2)]
    numeric = [isinstance(s[0], float) for s in slots]
    order = [(0, 1)]
    if permute:
        order = [(0, 1), (1, 0)]
    best = None
    for perm in order:
        errs = []
        for k, src in enumerate(P):
            az, el, di = slots[perm[k]]
            if not isinstance(az, float):
                continue
            errs.append((C.circ_diff(az, src['az']), abs(el - src['polar']) if isinstance(el, float) else None,
                         abs(di / 10.0 - src['dist']) if isinstance(di, float) else None))
        tot = sum(e[0] for e in errs)
        if (best is None or len(errs) > len(best[1]) or
                (len(errs) == len(best[1]) and tot < best[0] - 1e-9)):
            best = (tot, errs)
    return best[1], sum(numeric)


def score_loc(rows, scenes, permute=False):
    az, el, di = [], [], []
    slots_with_src = 0
    count_ok, n = 0, 0
    zero_scenes = zero_allnone = 0
    miss = fa = 0
    for r in rows:
        sc = scenes[r['id']]
        P = present(sc)
        pred = C.parse_fields(r['prediction'])
        errs, n_pred = loc_errors(pred, P, permute)
        for e in errs:
            az.append(e[0])
            if e[1] is not None:
                el.append(e[1])
            if e[2] is not None:
                di.append(e[2])
        slots_with_src += len(P)
        n += 1
        count_ok += int(n_pred == len(P))
        for i in (1, 2):
            has_num = isinstance(pred.get(('azimuth_degrees', i)), float)
            has_src = i <= len(P)
            miss += int(has_src and not has_num)
            fa += int(has_num and not has_src)
        if not P:
            zero_scenes += 1
            zero_allnone += all((field, slot) in pred and pred[field, slot] is None
                                for slot in (1, 2)
                                for field in ('azimuth_degrees', 'elevation_degrees', 'distance_meters'))
    return dict(mae_az_deg=float(np.mean(az)) if az else None, mae_el_deg=float(np.mean(el)) if el else None,
                mae_dist_m=float(np.mean(di)) if di else None, n_az=len(az), n_el=len(el), n_dist=len(di),
                coverage=len(az) / slots_with_src if slots_with_src else None, count_accuracy=count_ok / n if n else None,
                zero_speaker_scenes=zero_scenes, zero_speaker_all_none=zero_allnone, slot_misses=miss, slot_false_alarms=fa,
                acc10_az=float(np.mean(np.array(az) <= 10)) if az else None)


def transcripts_hyp(pred_text):
    f = C.parse_fields(pred_text)
    if not any(k[0] == 'transcript' for k in f):
        return pred_text, False
    parts = [f.get(('transcript', i)) for i in (1, 2)]
    return ' '.join(p for p in parts if isinstance(p, str)), True


def wer_stats(ws):
    kept = [w for w in ws if w <= 3.0]
    return dict(wer_mean_pct=100 * float(np.mean(kept)) if kept else None,
                wer_median_pct=100 * float(np.median(kept)) if kept else None, n=len(ws), filtered_over_3=len(ws) - len(kept))


def t4_hyp(pred_text):
    t = pred_text.strip().strip('`').strip()
    if C.norm_text(t) in ('', 'none'):
        return ''
    if '[' in t:
        s = t[t.index('[') + 1:]
        return s[:s.index(']')] if ']' in s else s
    return t


def score(rows, scenes):
    by = collections.defaultdict(list)
    for r in rows:
        by[r['task']].append(r)
    out = dict(n={t: len(v) for t, v in sorted(by.items())})
    if 'T1' in by:
        out['T1'] = dict(primary=score_loc(by['T1'], scenes), best_assignment=score_loc(by['T1'], scenes, permute=True))
    if 'T2' in by:
        ok = []
        cat = collections.defaultdict(list)
        rec = collections.defaultdict(list)
        unparsed = 0
        for r in by['T2']:
            w = C.norm_text(r['prediction']).split()
            p = w[0] if w else ''
            unparsed += int(p not in ('yes', 'no'))
            c = p == r['reference']
            ok.append(c)
            cat[r['category']].append(c)
            rec[r['reference']].append(c)
        out['T2'] = dict(accuracy_pct=100 * float(np.mean(ok)), n=len(ok), not_yes_no=unparsed,
                         by_category={k: 100 * float(np.mean(v)) for k, v in sorted(cat.items())},
                         recall_yes_pct=100 * float(np.mean(rec['yes'])), recall_no_pct=100 * float(np.mean(rec['no'])))
    if 'T3' in by:
        ws, formatted = [], 0
        for r in by['T3']:
            P = present(scenes[r['id']])
            if not P:
                continue
            hyp, fmt = transcripts_hyp(r['prediction'])
            formatted += int(fmt)
            ws.append(wer(' '.join(s['text'] for s in P), hyp))
        out['T3'] = dict(wer=wer_stats(ws), formatted_outputs=formatted, primary=score_loc(by['T3'], scenes),
                         best_assignment=score_loc(by['T3'], scenes, permute=True))
    if 'T4' in by:
        ws, acc, acc_by = [], [], collections.defaultdict(list)
        none_tgt = []
        for r in by['T4']:
            sc = scenes[r['id']]
            q = sc['qa'][r['qa']]
            hyp = t4_hyp(r['prediction'])
            tgt = q.get('target_source')
            if tgt is not None:
                ws.append(wer(sc['sources'][tgt]['text'], hyp))
            if C.norm_text(hyp) == '':
                c = tgt is None
            else:
                cands = [(wer(s['text'], hyp), i) for i, s in enumerate(sc['sources']) if not s['dropped']]
                c = bool(cands) and min(cands)[1] == tgt
            acc.append(c)
            acc_by[q['category']].append(c)
            if tgt is None:
                none_tgt.append(c)
        out['T4'] = dict(accuracy_pct=100 * float(np.mean(acc)), n=len(acc), wer=wer_stats(ws),
                         none_target_accuracy_pct=100 * float(np.mean(none_tgt)) if none_tgt else None, none_targets=len(none_tgt),
                         by_category={k: 100 * float(np.mean(v)) for k, v in sorted(acc_by.items())})
    return out


def main():
    split, conds = sys.argv[1], sys.argv[2:]
    scenes = {}
    for line in (C.OUT / f'data/specs-{split}.jsonl').read_text().splitlines():
        sc = json.loads(line)
        scenes[sc['id']] = sc
    res = {}
    for cond in conds:
        rows = [json.loads(l) for l in (C.OUT / f'eval/{cond}-{split}.jsonl').read_text().splitlines()]
        res[cond] = score(rows, scenes)
    (C.OUT / f'eval/score-A-{split}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
