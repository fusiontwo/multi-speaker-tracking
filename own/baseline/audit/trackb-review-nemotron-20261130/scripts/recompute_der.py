"""Recompute DER / SCA / MAE for the Nemotron Track B runs from the stored RTTMs (read-only; CPU only).

Two scorers:
  official    nemo.collections.asr.metrics.der.score_labels of the installed NeMo 9b3fd80 (md-eval-22 port), called exactly
              as the official e2e_diarize_speech.py does: UEM [offset, offset+duration], collar 0.0, ignore_overlap False.
  independent own event-based implementation: exact interval arithmetic over all segment boundaries inside the UEM,
              optimal one-to-one speaker mapping (Hungarian on overlap time), overlap scored, no collar.
Inputs are only read: <run>/audio.jsonl, the reference RTTM named there, <run>/rttm/<uid>.rttm, <run>/score.json.
Usage: python -I recompute_der.py OUT.json RUN_DIR [RUN_DIR ...]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read_rttm(path):
    segs = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if not f or f[0] != 'SPEAKER':
            continue
        start, dur, spk = float(f[3]), float(f[4]), f[7]
        if dur > 0:
            segs.append((start, start + dur, spk))
    return segs


def clip(segs, lo, hi):
    out = []
    for s, e, k in segs:
        s2, e2 = max(s, lo), min(e, hi)
        if e2 > s2:
            out.append((s2, e2, k))
    return out


def independent_scores(ref, hyp, lo, hi):
    ref, hyp = clip(ref, lo, hi), clip(hyp, lo, hi)
    rspk = sorted({k for *_, k in ref})
    hspk = sorted({k for *_, k in hyp})
    bounds = sorted({lo, hi, *[t for s, e, _ in ref + hyp for t in (s, e)]})
    b = np.array(bounds)
    mids = (b[:-1] + b[1:]) / 2
    w = np.diff(b)
    R = np.zeros((len(rspk), len(mids)), bool)
    H = np.zeros((len(hspk), len(mids)), bool)
    for s, e, k in ref:
        R[rspk.index(k)] |= (mids > s) & (mids < e)
    for s, e, k in hyp:
        H[hspk.index(k)] |= (mids > s) & (mids < e)
    nr, nh = R.sum(0), H.sum(0)
    total = float((nr * w).sum())
    miss = float((np.maximum(nr - nh, 0) * w).sum())
    fa = float((np.maximum(nh - nr, 0) * w).sum())
    if len(rspk) and len(hspk):
        ov = (R[:, None, :] & H[None, :, :]).astype(float) @ w
        ri, hi_ = linear_sum_assignment(-ov)
        correct = np.zeros(len(mids))
        for a, c in zip(ri, hi_):
            correct += (R[a] & H[c])
    else:
        correct = np.zeros(len(mids))
    conf = float(((np.minimum(nr, nh) - correct) * w).sum())
    return dict(total=total, miss=miss, fa=fa, conf=conf)


def count_in_region(segs, lo, hi):
    return len({k for s, e, k in segs if e > lo and s < hi})


def official_scores(rows, run):
    from nemo.collections.asr.metrics.der import _count_speakers_in_manifest_region, score_labels
    from nemo.collections.asr.parts.utils.speaker_utils import get_uem_object, labels_to_supervisions, rttm_to_labels
    refs, hyps, uems, mapping, counts = [], [], [], {}, []
    for row in rows:
        uid = Path(row['audio_filepath']).stem
        mapping[uid] = row
        start, end = row['offset'], row['offset'] + row['duration']
        ref = labels_to_supervisions(rttm_to_labels(row['rttm_filepath']), uid)
        hyp = labels_to_supervisions(rttm_to_labels(str(run / 'rttm' / (uid + '.rttm'))), uid, audio_end=end)
        refs.append([uid, ref])
        hyps.append([uid, hyp])
        uems.append(get_uem_object([[start, end]], uid))
        counts.append((_count_speakers_in_manifest_region(ref, row), _count_speakers_in_manifest_region(hyp, row)))
    _, _, (der, cer, fa, miss) = score_labels(mapping, refs, hyps, uems, collar=0.0, ignore_overlap=False, verbose=False)
    n = len(counts)
    return dict(DER_percent=100 * der, confusion_percent=100 * cer, false_alarm_percent=100 * fa, miss_percent=100 * miss,
                SCA_percent=100 * sum(a == b for a, b in counts) / n, speaker_count_MAE=sum(abs(a - b) for a, b in counts) / n)


def main():
    out_path = Path(sys.argv[1])
    report = {}
    for run in map(Path, sys.argv[2:]):
        rows = [json.loads(l) for l in (run / 'audio.jsonl').read_text().splitlines()]
        per, tot, counts = {}, dict(total=0.0, miss=0.0, fa=0.0, conf=0.0), []
        hashes = {}
        for row in rows:
            uid = Path(row['audio_filepath']).stem
            lo, hi = row['offset'], row['offset'] + row['duration']
            ref = read_rttm(row['rttm_filepath'])
            hyp_path = run / 'rttm' / (uid + '.rttm')
            hyp = read_rttm(hyp_path)
            hashes[uid] = dict(ref_rttm=hashlib.sha256(Path(row['rttm_filepath']).read_bytes()).hexdigest(),
                               hyp_rttm=hashlib.sha256(hyp_path.read_bytes()).hexdigest(),
                               ref_path=row['rttm_filepath'], audio=str(Path(row['audio_filepath']).resolve()),
                               duration=row['duration'], offset=row['offset'])
            s = independent_scores(ref, hyp, lo, hi)
            for k in tot:
                tot[k] += s[k]
            rc, hc = count_in_region(ref, lo, hi), count_in_region(hyp, lo, hi)
            counts.append((rc, hc))
            per[uid] = dict(DER_percent=100 * (s['miss'] + s['fa'] + s['conf']) / s['total'], ref_speakers=rc, hyp_speakers=hc,
                            ref_speech_s=s['total'])
        n = len(rows)
        indep = dict(DER_percent=100 * (tot['miss'] + tot['fa'] + tot['conf']) / tot['total'],
                     confusion_percent=100 * tot['conf'] / tot['total'], false_alarm_percent=100 * tot['fa'] / tot['total'],
                     miss_percent=100 * tot['miss'] / tot['total'], SCA_percent=100 * sum(a == b for a, b in counts) / n,
                     speaker_count_MAE=sum(abs(a - b) for a, b in counts) / n, ref_speech_s=tot['total'])
        official = official_scores(rows, run)
        stored = json.loads((run / 'score.json').read_text())
        report[run.name] = dict(recordings=n, official_recomputed=official, independent=indep, stored_score_json=stored,
                                max_abs_diff_official_vs_stored=max(abs(official[k] - stored[k]) for k in official),
                                max_abs_diff_independent_vs_official=max(abs(indep[k] - official[k]) for k in official),
                                per_recording=per, inputs=hashes)
        print(run.name, round(official['DER_percent'], 4), round(indep['DER_percent'], 4), round(stored['DER_percent'], 4),
              official['SCA_percent'], official['speaker_count_MAE'], flush=True)
    out_path.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
