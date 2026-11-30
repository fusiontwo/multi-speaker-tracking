"""Nemotron approved scope: per-meeting variation across CUDA/PyTorch stacks, from stored outputs only (CPU, read-only).

Runs per condition (AMI Test SDM Array1-01, AliMeeting Test Far; 30.4 / 1.04 / 0.64 / 0.32 s), all with NeMo 9b3fd80, checkpoint
52a4326, the card's arguments + max_batch_dur=3000:
  A    = outputs/nemo-official-cu13-<ch>-<lat>       torch 2.12.0+cu132 (official cu13 extra)
  B    = outputs/nemo-official-cu12-<ch>-<lat>       torch 2.11.0+cu129 (official cu12 extra)
  T28a = outputs/nemo-<ch>-<lat>                     torch 2.8.0+cu128 (NOT an official stack; diagnostic)
  T28b = outputs/nemo-independent-<ch>-<lat>         torch 2.8.0+cu128, second installation (diagnostic)
  plus same-stack repeats where they exist (A repeat at SDM 30.4 / 1.04).
Scoring: event-based exact interval DER (collar 0, overlap scored, UEM = [offset, offset+duration], Hungarian mapping), the
independent scorer of audit/trackb-review-nemotron-20261130/scripts/recompute_der.py, which equals the official NeMo scorer to
<1e-12 on every Track B run; corpus DER is also checked against each run's stored score.json. Speaker counts follow the official
rule (unique labels with a segment overlapping the manifest region).
Nothing is selected or fitted: every run of every stack is reported.
Usage: <python with numpy+scipy> -I stack_spread.py OUT.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

OUT = Path('/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs')
CARD = {  # card README @52a4326 (= every results revision since f9b0717c): DER, SCA %, MAE
    ('sdm', '30.4'): (11.14, 87.5, 0.125), ('sdm', '1.04'): (12.80, 87.5, 0.125),
    ('sdm', '0.64'): (13.06, 87.5, 0.125), ('sdm', '0.32'): (12.95, 87.5, 0.125),
    ('ali-far', '30.4'): (10.47, 100.0, 0.0), ('ali-far', '1.04'): (10.80, 95.0, 0.05),
    ('ali-far', '0.64'): (11.03, 85.0, 0.15), ('ali-far', '0.32'): (11.60, 85.0, 0.15),
}


def read_rttm(path):
    segs = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if f and f[0] == 'SPEAKER' and float(f[4]) > 0:
            segs.append((float(f[3]), float(f[3]) + float(f[4]), f[7]))
    return segs


def clip(segs, lo, hi):
    return [(max(s, lo), min(e, hi), k) for s, e, k in segs if min(e, hi) > max(s, lo)]


def score(ref, hyp, lo, hi):
    ref, hyp = clip(ref, lo, hi), clip(hyp, lo, hi)
    rspk, hspk = sorted({k for *_, k in ref}), sorted({k for *_, k in hyp})
    b = np.array(sorted({lo, hi, *[t for s, e, _ in ref + hyp for t in (s, e)]}))
    mids, w = (b[:-1] + b[1:]) / 2, np.diff(b)
    R = np.zeros((len(rspk), len(mids)), bool)
    H = np.zeros((len(hspk), len(mids)), bool)
    for s, e, k in ref:
        R[rspk.index(k)] |= (mids > s) & (mids < e)
    for s, e, k in hyp:
        H[hspk.index(k)] |= (mids > s) & (mids < e)
    nr, nh = R.sum(0), H.sum(0)
    correct = np.zeros(len(mids))
    if len(rspk) and len(hspk):
        ov = (R[:, None, :] & H[None, :, :]).astype(float) @ w
        for a, c in zip(*linear_sum_assignment(-ov)):
            correct += R[a] & H[c]
    return dict(total=float((nr * w).sum()), miss=float((np.maximum(nr - nh, 0) * w).sum()),
                fa=float((np.maximum(nh - nr, 0) * w).sum()), conf=float(((np.minimum(nr, nh) - correct) * w).sum()))


def count(segs, lo, hi):
    return len({k for s, e, k in segs if e > lo and s < hi})


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_record(folder):
    rows = [json.loads(l) for l in (folder / 'audio.jsonl').read_text().splitlines() if l.strip()]
    per, inputs = {}, {}
    for row in rows:
        uid = Path(row['audio_filepath']).stem
        lo, hi = row['offset'], row['offset'] + row['duration']
        ref = read_rttm(row['rttm_filepath'])
        hyp = read_rttm(folder / 'rttm' / f'{uid}.rttm')
        s = score(ref, hyp, lo, hi)
        audio = (folder / Path(row['audio_filepath']).name) if not Path(row['audio_filepath']).is_absolute() else Path(row['audio_filepath'])
        audio = audio.resolve()
        inputs[uid] = dict(ref_sha256=sha(row['rttm_filepath']), audio=audio.name, audio_bytes=audio.stat().st_size,
                           offset=row['offset'], duration=row['duration'])
        per[uid] = dict(err_s=s['miss'] + s['fa'] + s['conf'], miss_s=s['miss'], fa_s=s['fa'], conf_s=s['conf'], ref_s=s['total'],
                        ref_spk=count(ref, lo, hi), hyp_spk=count(hyp, lo, hi))
    tot = {k: sum(v[k] for v in per.values()) for k in ('err_s', 'miss_s', 'fa_s', 'conf_s', 'ref_s')}
    n = len(per)
    corpus = dict(DER=100 * tot['err_s'] / tot['ref_s'], miss=100 * tot['miss_s'] / tot['ref_s'], fa=100 * tot['fa_s'] / tot['ref_s'],
                  conf=100 * tot['conf_s'] / tot['ref_s'], SCA=100 * sum(v['ref_spk'] == v['hyp_spk'] for v in per.values()) / n,
                  MAE=sum(abs(v['ref_spk'] - v['hyp_spk']) for v in per.values()) / n, ref_s=tot['ref_s'])
    stored = json.loads((folder / 'score.json').read_text()) if (folder / 'score.json').is_file() else None
    rttm_hash = hashlib.sha256(''.join(sha(folder / 'rttm' / f'{u}.rttm') for u in sorted(per)).encode()).hexdigest()
    return dict(per=per, corpus=corpus, inputs=inputs, stored_DER=stored and stored['DER_percent'],
                stored_check=None if not stored else abs(stored['DER_percent'] - corpus['DER']) < 1e-9, rttm_set_sha256=rttm_hash)


def main():
    report = {}
    for ch in ('sdm', 'ali-far'):
        for lat in ('30.4', '1.04', '0.64', '0.32'):
            names = {'A_cu13': f'nemo-official-cu13-{ch}-{lat}', 'B_cu12': f'nemo-official-cu12-{ch}-{lat}',
                     'T28a_torch280': f'nemo-{ch}-{lat}', 'T28b_torch280': f'nemo-independent-{ch}-{lat}',
                     'A_repeat': f'nemo-official-cu13-{ch}-{lat}-repeat'}
            runs = {k: run_record(OUT / v) for k, v in names.items() if (OUT / v / 'rttm').is_dir() and (OUT / v / 'audio.jsonl').is_file()}
            ref_inputs = runs['A_cu13']['inputs']
            same_inputs = {k: r['inputs'] == ref_inputs for k, r in runs.items()}
            card = CARD[(ch, lat)]
            ders = {k: r['corpus']['DER'] for k, r in runs.items()}
            distinct = sorted({round(v, 10) for k, v in ders.items()})
            uids = sorted(ref_inputs)
            a, b = runs['A_cu13']['per'], runs['B_cu12']['per']
            tot_ref = runs['A_cu13']['corpus']['ref_s']
            # per-meeting contribution of the A-B difference to the corpus DER (points)
            contrib = {u: 100 * (a[u]['err_s'] - b[u]['err_s']) / tot_ref for u in uids}
            per_meeting = {u: {k: dict(DER=100 * r['per'][u]['err_s'] / r['per'][u]['ref_s'], hyp_spk=r['per'][u]['hyp_spk'])
                               for k, r in runs.items()} | dict(ref_spk=a[u]['ref_spk'], ref_s=a[u]['ref_s'],
                                                               A_minus_B_corpus_points=contrib[u])
                           for u in uids}
            order = sorted(uids, key=lambda u: -abs(contrib[u]))
            cum, top = 0.0, []
            for u in order:
                cum += contrib[u]
                top.append(dict(uid=u, A_minus_B_points=round(contrib[u], 4), cumulative=round(cum, 4)))
            # what corpus DER each stack would give if one stack's per-meeting outputs were mixed with the other's
            # (leave-one-meeting-swapped): how many meetings decide whether the row is inside 0.10
            swap = {}
            for u in uids:
                for x, y in (('A_cu13', 'B_cu12'), ('B_cu12', 'A_cu13')):
                    e = sum(runs[x]['per'][v]['err_s'] for v in uids if v != u) + runs[y]['per'][u]['err_s']
                    swap.setdefault(u, {})[f'{x}_with_{y}_for_this_meeting'] = round(100 * e / tot_ref, 4)
            count_diffs = [dict(uid=u, ref=a[u]['ref_spk'], **{k: r['per'][u]['hyp_spk'] for k, r in runs.items()})
                           for u in uids if len({r['per'][u]['hyp_spk'] for r in runs.values()}) > 1]
            spread = max(ders.values()) - min(ders.values())
            report[f'{ch}-{lat}'] = dict(
                card=dict(DER=card[0], SCA=card[1], MAE=card[2]),
                runs={k: dict(folder=names[k], **{m: round(v, 6) for m, v in r['corpus'].items()},
                              gap_DER=round(r['corpus']['DER'] - card[0], 4), gap_SCA=round(r['corpus']['SCA'] - card[1], 4),
                              gap_MAE=round(r['corpus']['MAE'] - card[2], 4),
                              inside_0_10=bool(abs(r['corpus']['DER'] - card[0]) <= 0.10 and abs(r['corpus']['SCA'] - card[1]) < 1e-9
                                               and abs(r['corpus']['MAE'] - card[2]) < 1e-9),
                              stored_DER_matches=r['stored_check'], rttm_set_sha256=r['rttm_set_sha256'],
                              same_inputs_as_A=same_inputs[k]) for k, r in runs.items()},
                distinct_corpus_DER_values=distinct,
                spread_max_minus_min=round(spread, 4),
                card_inside_observed_range=bool(min(ders.values()) <= card[0] <= max(ders.values())),
                card_distance_to_nearest_run=round(min(abs(v - card[0]) for v in ders.values()), 4),
                A_minus_B=round(ders['A_cu13'] - ders['B_cu12'], 4),
                meetings_ranked_by_A_minus_B=top,
                meetings_with_abs_A_minus_B_over_0_01_points=sum(abs(c) > 0.01 for c in contrib.values()),
                single_meeting_swaps=swap,
                speaker_count_differences=count_diffs,
                per_meeting=per_meeting)
            print(f'{ch:7s} {lat:5s} card {card[0]:6.2f} ' + ' '.join(f'{k}={v:.4f}' for k, v in ders.items()) +
                  f' spread {spread:.3f} card_in_range {report[f"{ch}-{lat}"]["card_inside_observed_range"]}'
                  f' SCA ' + ','.join(f"{k}:{r['corpus']['SCA']:.2f}" for k, r in runs.items()), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
