"""LS-EEND error localisation on the stored paper-faithful S=5 outputs (directive 18:49, 2026-12-02; CPU only, no inference).

Frame-level re-implementation of the official metrics.py gen_ref count (10 ms reference from the official label rule
np.rint(t*100) over the reco2dur extent, hypothesis = 100 ms decisions held over [10i, 10i+10) frames, pyannote Hungarian
mapping on co-occurrence, per-frame miss / false alarm / confusion). Every meeting is checked against the stored per-recording
components of score.json (must be equal) before any aggregate is reported.

Run: nice -n 10 taskset -c 12-15 .artifacts/env/lseend/bin/python -I -B recipes/lseend_errloc_20261202.py {frames|ib4002}
"""
import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
PF = ROOT / 'outputs/lseend-paperfaithful-20261202/A'
OUT = ROOT / 'outputs/lseend-errloc-20261202'
WAV = ROOT / 'src/ami/word_and_vocalsounds/rttms'
SUB = 10            # subsampling: one hypothesis frame = 10 reference frames of 10 ms
BLOCK = 500         # recurrent_chunk_size (retention block) in 100 ms frames = 50 s
ADAPT_MAX_S = 1600  # longest adaptation segment of the paper's AMI recipe (v2 tex:504)


def kaldi(split):
    d = PF / f'data-{split}'
    utt2spk = dict(l.split() for l in (d / 'utt2spk').read_text().splitlines())
    segs = {}
    for l in (d / 'segments').read_text().splitlines():
        utt, rec, st, et = l.split()
        segs.setdefault(rec, []).append((utt, float(st), float(et)))
    dur = {l.split()[0]: float(l.split()[1]) for l in (d / 'reco2dur').read_text().splitlines()}
    order = [l.split()[0] for l in (d / 'wav.scp').read_text().splitlines()]
    return order, utt2spk, segs, dur


def reference(rec, utt2spk, segs, dur):
    """Official label rule (feature.py:285-315, diarization_dataset.py:68-69): returns T (frames x speakers), speakers."""
    end = int(int(dur * 8000 / 80) / SUB) * SUB
    speakers = np.unique([utt2spk[u] for u, _, _ in segs]).tolist()
    T = np.zeros((end, len(speakers)), dtype=np.int8)
    for u, st, et in segs:
        s, e = int(np.rint(st * 8000 / 80)), int(np.rint(et * 8000 / 80))
        rs = s if 0 <= s < end else None
        re_ = e if 0 < e <= end else None
        if rs is not None or re_ is not None:
            T[rs:re_, speakers.index(utt2spk[u])] = 1
    return T, speakers


def hungarian(ref, hyp):
    from scipy.optimize import linear_sum_assignment
    ra = [j for j in range(ref.shape[1]) if ref[:, j].any()]
    ha = [k for k in range(hyp.shape[1]) if hyp[:, k].any()]
    # pyannote label order: reference labels are str(index after first-appearance sort), hypothesis str(head)
    first = [int(np.argmax(ref[:, j])) for j in ra]
    ra = [j for _, j in sorted(zip(first, ra))]
    ref_labels = sorted(range(len(ra)), key=str)            # labels '0','1',... sorted as strings
    ra = [ra[i] for i in ref_labels]
    ha = [ha[i] for i in sorted(range(len(ha)), key=lambda i: str(ha[i]))]
    co = np.array([[int((hyp[:, k] & ref[:, j]).sum()) for j in ra] for k in ha]) if ha and ra else np.zeros((0, 0))
    mapping = {}
    if co.size:
        for a, b in zip(*linear_sum_assignment(-co)):
            if co[a, b] > 0:
                mapping[ha[a]] = ra[b]
    return mapping


def frame_errors(T, hyp100):
    """Per-frame counts on the union extent. Returns dict of arrays (10 ms frames) and the mapping."""
    n = T.shape[0]
    H = np.repeat(hyp100, SUB, axis=0)
    assert H.shape[0] == n, (H.shape, n)
    mapping = hungarian(T, H)
    n_ref = T.sum(1).astype(np.int32)
    n_hyp = H.sum(1).astype(np.int32)
    correct = np.zeros(n, np.int32)
    covered = np.zeros_like(T)
    for h, r in mapping.items():
        both = (H[:, h] & T[:, r]).astype(np.int8)
        correct += both
        covered[:, r] = both
    miss = np.maximum(0, n_ref - n_hyp)
    fa = np.maximum(0, n_hyp - n_ref)
    conf = np.minimum(n_ref, n_hyp) - correct
    uncovered = T.astype(np.int8) - covered                 # per reference speaker: active but its mapped head is not
    return dict(n_ref=n_ref, n_hyp=n_hyp, miss=miss, fa=fa, conf=conf, uncovered=uncovered, H=H), mapping


def load_rttm(path):
    out = []
    for l in Path(path).read_text().splitlines():
        p = l.split()
        out.append((p[7], float(p[3]), float(p[3]) + float(p[4])))
    return out


def lag_scan(a, b, lags):
    """agreement (fraction of equal frames) of binary a shifted by lag against b; positive lag = a moved later."""
    res = {}
    n = len(a)
    for L in lags:
        if L >= 0:
            x, y = a[:n - L], b[L:]
        else:
            x, y = a[-L:], b[:n + L]
        res[L] = float((x == y).mean())
    return res


def cmd_frames(args):
    import h5py
    rec_out = dict(created='2026-12-02', source=str(PF), note=__doc__.splitlines()[0], splits={})
    for split in ('test', 'dev'):
        order, utt2spk, segs, dur = kaldi(split)
        stored = json.loads((PF / f'run-{split}-S5/score.json').read_text())['raw']['per_recording']
        agg = dict(total=0, miss=0, fa=0, conf=0)
        tbin = {}                   # 100 s bins of absolute time
        blockpos = np.zeros((BLOCK // 50, 4), np.int64)     # 5 s bins of position inside the 50 s block: ref, miss, fa, conf
        before_after = {k: dict(total=0, err=0) for k in ('before_1600s', 'after_1600s')}
        aftersil = {}
        speakers, utts, fa_src = [], [], dict(fa_in_vocalsound_only=0, fa_in_other_speech_word=0, fa_in_silence=0)
        lag_sad, lag_energy = {}, {}
        checks = {}
        for rec in order:
            T, spk = reference(rec, utt2spk, segs[rec], dur[rec])
            logits = np.load(PF / f'run-{split}-S5/outputs/data/onl_allspk_version_10w_ver_204_ch_ver_88/preds/{rec}.npy')
            th = h5py.File(PF / f'run-{split}-S5/h5/{rec}.h5', 'r')['T_hat'][:]
            hyp = (th > 0.5).astype(np.int8)
            assert np.array_equal(hyp, (logits > 0).astype(np.int8))
            fe, mapping = frame_errors(T, hyp)
            comp = dict(total=int(fe['n_ref'].sum()), miss=int(fe['miss'].sum()), fa=int(fe['fa'].sum()), conf=int(fe['conf'].sum()))
            st = stored[rec]
            ok = (comp['total'] == st['total'] and comp['miss'] == st['missed detection'] and comp['fa'] == st['false alarm']
                  and comp['conf'] == st['confusion'])
            checks[rec] = dict(equal_to_metrics_py=ok, ours=comp, metrics_py={k: st[k] for k in ('total', 'missed detection',
                                                                                                    'false alarm', 'confusion')})
            assert ok, (rec, comp, st)
            for k in agg:
                agg[k] += comp[k]
            err = fe['miss'] + fe['fa'] + fe['conf']
            n = len(err)
            idx = np.arange(n)
            # absolute time bins (100 s = 10,000 frames)
            for b in range(0, n, 10000):
                d = tbin.setdefault(b // 100, dict(total=0, err=0, meetings=0))
                d['total'] += int(fe['n_ref'][b:b + 10000].sum())
                d['err'] += int(err[b:b + 10000].sum())
                d['meetings'] += 1
            cut = ADAPT_MAX_S * 100
            before_after['before_1600s']['total'] += int(fe['n_ref'][:cut].sum())
            before_after['before_1600s']['err'] += int(err[:cut].sum())
            before_after['after_1600s']['total'] += int(fe['n_ref'][cut:].sum())
            before_after['after_1600s']['err'] += int(err[cut:].sum())
            # position inside the 50 s retention block (hypothesis frame index // 10 mod 500 -> 5 s bins)
            pos = ((idx // SUB) % BLOCK) // 50
            for c, arr in enumerate((fe['n_ref'], fe['miss'], fe['fa'], fe['conf'])):
                blockpos[:, c] += np.bincount(pos, weights=arr, minlength=BLOCK // 50).astype(np.int64)
            # time since the end of the last reference silence of >= 2 / 5 / 10 s (all speakers silent)
            speech = fe['n_ref'] > 0
            for gap_s in (2, 5, 10):
                g = gap_s * 100
                run = np.zeros(n, np.int64)
                c = 0
                for i in range(n):
                    c = 0 if speech[i] else c + 1
                    run[i] = c
                # frames within the first 5 s after a silence of >= g frames ended
                after = np.zeros(n, bool)
                ends = np.where((~speech[:-1]) & speech[1:] & (run[:-1] >= g))[0] + 1
                for e in ends:
                    after[e:e + 500] = True
                d = aftersil.setdefault(f'first_5s_after_silence_ge_{gap_s}s', dict(total=0, err=0, other_total=0, other_err=0, events=0))
                d['total'] += int(fe['n_ref'][after].sum())
                d['err'] += int(err[after].sum())
                d['other_total'] += int(fe['n_ref'][~after].sum())
                d['other_err'] += int(err[~after].sum())
                d['events'] += len(ends)
            # per reference speaker
            for j, s in enumerate(spk):
                mapped = [h for h, r in mapping.items() if r == j]
                speakers.append(dict(split=split, rec=rec, speaker=s, mapped_head=mapped[0] if mapped else None,
                                     speech_s=float(T[:, j].sum()) / 100, uncovered_s=float(fe['uncovered'][:, j].sum()) / 100))
            # per utterance (segment) of the reference
            for u, st_, et_ in segs[rec]:
                j = spk.index(utt2spk[u])
                s, e = int(np.rint(st_ * 100)), min(int(np.rint(et_ * 100)), n)
                if e <= s:
                    continue
                utts.append(dict(split=split, rec=rec, utt=u, speaker=utt2spk[u], start=st_, end=et_, dur_s=(e - s) / 100,
                                 uncovered_s=float(fe['uncovered'][s:e, j].sum()) / 100,
                                 overlap_frac=float((fe['n_ref'][s:e] > 1).mean())))
            # false alarm source: word_and_vocalsounds reference (laughter and other vocal sounds are not in only_words)
            wv = np.zeros(n, bool)
            for _, a, b in load_rttm(WAV / split / f'{rec}.rttm'):
                wv[int(np.rint(a * 100)):int(np.rint(b * 100))] = True
            fa = fe['fa']
            fa_src['fa_in_vocalsound_only'] += int(fa[wv & ~speech].sum())
            fa_src['fa_in_silence'] += int(fa[~wv & ~speech].sum())
            fa_src['fa_in_other_speech_word'] += int(fa[speech].sum())
            # alignment: hypothesis SAD vs reference SAD at 10 ms
            sad_h = (fe['n_hyp'] > 0).astype(np.int8)
            sad_r = speech.astype(np.int8)
            for L, v in lag_scan(sad_h, sad_r, range(-15, 16)).items():
                lag_sad[L] = lag_sad.get(L, 0.0) + v * n
            # alignment: log energy of the 8 kHz audio (10 ms frames, centred like the official STFT) vs reference SAD
            import soundfile as sf
            x, _ = sf.read(str(PF / f'data-{split}' / f'{rec}.wav'))
            x = np.pad(x[:n * 80], (100, 100))
            fr = np.lib.stride_tricks.sliding_window_view(x, 200)[::80][:n]
            le = np.log10((fr ** 2).mean(1) + 1e-10)
            thr = np.median(le)
            sad_e = (le > thr).astype(np.int8)
            for L, v in lag_scan(sad_e, sad_r, range(-15, 16)).items():
                lag_energy[L] = lag_energy.get(L, 0.0) + v * n
            print(split, rec, 'ok', comp, flush=True)
        tot_frames = sum(int(int(dur[r] * 100) / 10) * 10 for r in order)
        rate = lambda d: 100 * d['err'] / d['total'] if d['total'] else None
        bp = [dict(block_pos_s=[5 * i, 5 * i + 5], ref=int(r[0]), DER=100 * float(r[1] + r[2] + r[3]) / r[0],
                   miss=100 * float(r[1]) / r[0], fa=100 * float(r[2]) / r[0], conf=100 * float(r[3]) / r[0]) for i, r in enumerate(blockpos)]
        spk_sorted = sorted(speakers, key=lambda d: -d['uncovered_s'])
        err_total = (agg['miss'] + agg['conf']) / 100
        utt_bins = {}
        for u in utts:
            k = '<0.5s' if u['dur_s'] < 0.5 else '0.5-1s' if u['dur_s'] < 1 else '1-2s' if u['dur_s'] < 2 else '2-5s' if u['dur_s'] < 5 else '>=5s'
            d = utt_bins.setdefault(k, dict(utterances=0, speech_s=0.0, uncovered_s=0.0))
            d['utterances'] += 1
            d['speech_s'] += u['dur_s']
            d['uncovered_s'] += u['uncovered_s']
        for d in utt_bins.values():
            d['uncovered_pct'] = 100 * d['uncovered_s'] / d['speech_s']
        rec_out['splits'][split] = dict(
            check_all_meetings_equal_to_metrics_py=all(c['equal_to_metrics_py'] for c in checks.values()),
            pooled=dict(DER=100 * (agg['miss'] + agg['fa'] + agg['conf']) / agg['total'], **agg),
            time_bins_100s={str(k): dict(v, DER=rate(v)) for k, v in sorted(tbin.items())},
            before_after_1600s={k: dict(v, DER=rate(v)) for k, v in before_after.items()},
            retention_block_position=bp,
            after_long_silence={k: dict(v, DER_after=100 * v['err'] / v['total'] if v['total'] else None,
                                        DER_elsewhere=100 * v['other_err'] / v['other_total']) for k, v in aftersil.items()},
            speakers_top10=spk_sorted[:10],
            speaker_error_concentration=dict(
                speakers=len(speakers), miss_plus_confusion_s=err_total,
                share_top5=sum(d['uncovered_s'] for d in spk_sorted[:5]) / err_total,
                share_top10=sum(d['uncovered_s'] for d in spk_sorted[:10]) / err_total),
            utterance_duration_bins=utt_bins,
            utterances_top15=sorted(utts, key=lambda d: -d['uncovered_s'])[:15],
            false_alarm_source=dict(fa_src, fa_total=agg['fa'],
                                    share_vocalsound_only=fa_src['fa_in_vocalsound_only'] / agg['fa']),
            alignment=dict(
                hyp_sad_vs_ref_sad_agreement={str(k): v / tot_frames for k, v in sorted(lag_sad.items())},
                best_lag_hyp_10ms=max(lag_sad, key=lag_sad.get),
                energy_sad_vs_ref_sad_agreement={str(k): v / tot_frames for k, v in sorted(lag_energy.items())},
                best_lag_energy_10ms=max(lag_energy, key=lag_energy.get),
                note='positive lag = first signal moved later; best lag -k means the signal is k x 10 ms late'),
            per_meeting_check=checks)
        r = rec_out['splits'][split]
        print(split, 'pooled', r['pooled'], 'before/after 1600 s', {k: round(v['DER'], 2) for k, v in r['before_after_1600s'].items()})
        print('  block position DER (5 s bins):', [round(b['DER'], 2) for b in bp])
        print('  after silence:', {k: (round(v['DER_after'], 2), round(v['DER_elsewhere'], 2), v['events']) for k, v in r['after_long_silence'].items()})
        print('  speakers top5 share %.3f top10 %.3f' % (r['speaker_error_concentration']['share_top5'], r['speaker_error_concentration']['share_top10']))
        print('  top speakers:', [(d['rec'], d['speaker'], round(d['uncovered_s']), round(d['speech_s'])) for d in spk_sorted[:6]])
        print('  utt bins:', {k: (v['utterances'], round(v['uncovered_pct'], 1)) for k, v in utt_bins.items()})
        print('  FA source:', r['false_alarm_source'])
        print('  best lag hyp %s energy %s' % (r['alignment']['best_lag_hyp_10ms'], r['alignment']['best_lag_energy_10ms']))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'frames.json').write_text(json.dumps(rec_out, indent=1) + '\n')


def cmd_ib4002(args):
    """Windowed evolution of the output heads for IB4002 (collapse) and IB4001 (same four participants, normal)."""
    import h5py
    order, utt2spk, segs, dur = kaldi('dev')
    res = {}
    for rec in ('IB4002', 'IB4001'):
        T, spk = reference(rec, utt2spk, segs[rec], dur[rec])
        logits = np.load(PF / f'run-dev-S5/outputs/data/onl_allspk_version_10w_ver_204_ch_ver_88/preds/{rec}.npy')
        hyp = (logits > 0).astype(np.int8)
        fe, mapping = frame_errors(T, hyp)
        T100 = T[::SUB]                                         # reference at the hypothesis rate (window statistics only)
        prob = 1 / (1 + np.exp(-logits))
        W = 300                                                 # 30 s windows
        rows = []
        for w in range(0, hyp.shape[0], W):
            h, t, p = hyp[w:w + W], T100[w:w + W], prob[w:w + W]
            co = (t.T.astype(int) @ h.astype(int))              # ref x head co-activity (100 ms frames)
            rows.append(dict(t_s=[w / 10, (w + len(h)) / 10], ref_active_s=(t.sum(0) / 10).tolist(),
                             head_active_s=(h.sum(0) / 10).tolist(), co_activity_s=(co / 10).tolist(),
                             mean_prob=p.mean(0).round(4).tolist(),
                             frames_second_head_above_0_3=int(((np.sort(p, 1)[:, -2]) > 0.3).sum()),
                             err_10ms=int((fe['miss'] + fe['fa'] + fe['conf'])[w * SUB:(w + W) * SUB].sum()),
                             ref_10ms=int(fe['n_ref'][w * SUB:(w + W) * SUB].sum())))
        # speaker levels in the headset mix: RMS of frames where exactly one reference speaker talks
        import soundfile as sf
        x, _ = sf.read(str(PF / 'data-dev' / f'{rec}.wav'))
        n = T.shape[0]
        fr = x[:n * 80].reshape(n, 80)
        rms = np.sqrt((fr ** 2).mean(1))
        solo = {s: float(20 * np.log10(np.median(rms[(T[:, j] == 1) & (T.sum(1) == 1)]) + 1e-12)) for j, s in enumerate(spk)}
        sil = float(20 * np.log10(np.median(rms[T.sum(1) == 0]) + 1e-12))
        first_active = {k: (float(np.argmax(hyp[:, k]) / 10) if hyp[:, k].any() else None) for k in range(hyp.shape[1])}
        res[rec] = dict(speakers=spk, mapping={str(h): spk[r] for h, r in mapping.items()},
                        ref_speech_s=(T.sum(0) / 100).tolist(), head_active_s=(hyp.sum(0) / 10).tolist(),
                        head_first_active_s=first_active, solo_speech_level_dBFS_median=solo, silence_level_dBFS_median=sil,
                        DER=100 * float((fe['miss'] + fe['fa'] + fe['conf']).sum()) / float(fe['n_ref'].sum()),
                        windows_30s=rows)
        print(rec, 'mapping', res[rec]['mapping'], 'heads active s', res[rec]['head_active_s'], 'first active', first_active)
        print('  solo levels dBFS', {k: round(v, 1) for k, v in solo.items()}, 'silence', round(sil, 1))
        for r in rows[:6] + rows[-3:]:
            print('  ', r['t_s'], 'ref', [round(v) for v in r['ref_active_s']], 'heads', [round(v) for v in r['head_active_s']],
                  'p2>0.3', r['frames_second_head_above_0_3'], 'DER %.0f' % (100 * r['err_10ms'] / max(r['ref_10ms'], 1)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'ib4002_heads.json').write_text(json.dumps(res, indent=1) + '\n')


def cmd_refine(args):
    """(a) within-meeting DER before / after 1600 s for meetings longer than 2000 s; (b) share of the error in the first
    5 s after a >= 2 s silence; (c) for the 10 speakers with most uncovered time: the head active during their solo speech and
    the reference speaker that head is mapped to (speaker merge), and when the speaker first talks; (d) DER and a simple
    SNR (median 10 ms RMS of single-speaker reference frames minus that of reference silence, dB) per AMI site."""
    import h5py
    import soundfile as sf
    res = dict(created='2026-12-02', splits={})
    for split in ('test', 'dev'):
        order, utt2spk, segs, dur = kaldi(split)
        long_cmp = dict(before=[0, 0], after=[0, 0], meetings=[])
        sil = dict(err_after=0, err_total=0, ref_after=0, ref_total=0)
        spk_rows, site = [], {}
        for rec in order:
            T, spk = reference(rec, utt2spk, segs[rec], dur[rec])
            hyp = (h5py.File(PF / f'run-{split}-S5/h5/{rec}.h5', 'r')['T_hat'][:] > 0.5).astype(np.int8)
            fe, mapping = frame_errors(T, hyp)
            err = fe['miss'] + fe['fa'] + fe['conf']
            n = len(err)
            if n > 200000:
                c = ADAPT_MAX_S * 100
                long_cmp['before'][0] += int(err[:c].sum()); long_cmp['before'][1] += int(fe['n_ref'][:c].sum())
                long_cmp['after'][0] += int(err[c:].sum()); long_cmp['after'][1] += int(fe['n_ref'][c:].sum())
                long_cmp['meetings'].append(dict(rec=rec, dur_s=n / 100, DER_before=100 * err[:c].sum() / fe['n_ref'][:c].sum(),
                                                 DER_after=100 * err[c:].sum() / fe['n_ref'][c:].sum()))
            speech = fe['n_ref'] > 0
            run, cnt = np.zeros(n, np.int64), 0
            for i in range(n):
                cnt = 0 if speech[i] else cnt + 1
                run[i] = cnt
            after = np.zeros(n, bool)
            for e in np.where((~speech[:-1]) & speech[1:] & (run[:-1] >= 200))[0] + 1:
                after[e:e + 500] = True
            sil['err_after'] += int(err[after].sum()); sil['err_total'] += int(err.sum())
            sil['ref_after'] += int(fe['n_ref'][after].sum()); sil['ref_total'] += int(fe['n_ref'].sum())
            H = fe['H']
            inv = {r: h for h, r in mapping.items()}
            for j, s in enumerate(spk):
                solo = (T[:, j] == 1) & (T.sum(1) == 1)
                act = H[solo].sum(0)
                top = int(np.argmax(act)) if act.any() else None
                spk_rows.append(dict(split=split, rec=rec, speaker=s, speech_s=float(T[:, j].sum()) / 100,
                                     uncovered_s=float(fe['uncovered'][:, j].sum()) / 100, own_head=inv.get(j),
                                     solo_s=float(solo.sum()) / 100, solo_head_activity_s=(act / 100).tolist(),
                                     dominant_head_in_solo=top,
                                     dominant_head_mapped_to=(spk[mapping[top]] if top is not None and top in mapping else None),
                                     solo_frames_with_no_head_pct=100 * float((H[solo].sum(1) == 0).mean()) if solo.any() else None,
                                     first_speech_s=float(np.argmax(T[:, j])) / 100))
            x, _ = sf.read(str(PF / f'data-{split}' / f'{rec}.wav'))
            rms = np.sqrt((x[:n * 80].reshape(n, 80) ** 2).mean(1)) + 1e-12
            one = T.sum(1) == 1
            snr = 20 * np.log10(np.median(rms[one])) - 20 * np.log10(np.median(rms[T.sum(1) == 0]))
            k = rec[:2]
            d = site.setdefault(k, dict(meetings=0, err=0, ref=0, snr_db=[]))
            d['meetings'] += 1; d['err'] += int(err.sum()); d['ref'] += int(fe['n_ref'].sum()); d['snr_db'].append(round(float(snr), 2))
            d.setdefault('per_meeting', {})[rec] = dict(DER=100 * float(err.sum()) / float(fe['n_ref'].sum()), snr_db=float(snr))
        top = sorted(spk_rows, key=lambda r: -r['uncovered_s'])[:10]
        for v in site.values():
            v['DER'] = 100 * v['err'] / v['ref']
            v['snr_db_median'] = float(np.median(v['snr_db']))
        res['splits'][split] = dict(
            long_meetings_within=dict(DER_before_1600s=100 * long_cmp['before'][0] / long_cmp['before'][1],
                                      DER_after_1600s=100 * long_cmp['after'][0] / long_cmp['after'][1],
                                      meetings=long_cmp['meetings']),
            after_silence_ge_2s_first_5s=dict(share_of_error=sil['err_after'] / sil['err_total'],
                                              share_of_reference=sil['ref_after'] / sil['ref_total']),
            top10_speakers=top, sites=site)
        r = res['splits'][split]
        print(split, 'long meetings', len(long_cmp['meetings']), 'within DER before/after 1600 s %.2f / %.2f' % (
            r['long_meetings_within']['DER_before_1600s'], r['long_meetings_within']['DER_after_1600s']))
        print('  after-silence share of error %.3f of reference %.3f' % (r['after_silence_ge_2s_first_5s']['share_of_error'],
                                                                         r['after_silence_ge_2s_first_5s']['share_of_reference']))
        for t in top:
            print('  ', t['rec'], t['speaker'], 'unc %d/%d s' % (t['uncovered_s'], t['speech_s']), 'own head', t['own_head'],
                  'solo dominant head', t['dominant_head_in_solo'], '->', t['dominant_head_mapped_to'],
                  'no-head %.0f%%' % (t['solo_frames_with_no_head_pct'] or 0), 'first %.0f s' % t['first_speech_s'])
        print('  sites', {k: (v['meetings'], round(v['DER'], 2), v['snr_db_median']) for k, v in site.items()})
    (OUT / 'refine.json').write_text(json.dumps(res, indent=1) + '\n')


def f0_track(x, sr=8000, win=320, hop=160):
    """Autocorrelation F0 (60-400 Hz) per 40 ms window; returns (f0, voiced) arrays."""
    fr = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    fr = fr - fr.mean(1, keepdims=True)
    lo, hi = sr // 400, sr // 60
    spec = np.fft.rfft(fr, 2 * win, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :win]
    ac = ac / np.maximum(ac[:, :1], 1e-12)
    lag = lo + np.argmax(ac[:, lo:hi], axis=1)
    peak = ac[np.arange(len(ac)), lag]
    return sr / lag, peak > 0.5


def cmd_f0(args):
    """Model-free check of the reference <-> audio speaker correspondence: median F0 of each reference speaker's single-speaker
    frames (AMI speaker IDs start with F/M = sex). IB4002 against IB4001 (same participants) and every dev/eval meeting."""
    import soundfile as sf
    res = dict(created='2026-12-02', method='autocorrelation F0, 40 ms windows / 20 ms hop, voiced if normalised peak > 0.5, '
               'windows fully inside single-speaker reference regions; median over voiced windows', meetings={})
    mismatch = []
    for split in ('test', 'dev'):
        order, utt2spk, segs, dur = kaldi(split)
        for rec in order:
            T, spk = reference(rec, utt2spk, segs[rec], dur[rec])
            x, sr = sf.read(str(PF / f'data-{split}' / f'{rec}.wav'))
            f0, voiced = f0_track(x[:T.shape[0] * 80])
            # window k covers samples [160k, 160k+320) = 10 ms frames [2k, 2k+4)
            nwin = len(f0)
            single = (T.sum(1) == 1)
            rows = {}
            for j, s in enumerate(spk):
                own = single & (T[:, j] == 1)
                ok = np.array([own[2 * k:2 * k + 4].all() for k in range(nwin)]) & voiced
                med = float(np.median(f0[ok])) if ok.sum() >= 50 else None
                rows[s] = dict(voiced_windows=int(ok.sum()), median_f0_hz=med)
                if med is not None and ((s[0] == 'F' and med < 150) or (s[0] == 'M' and med > 165)):
                    mismatch.append(dict(split=split, rec=rec, speaker=s, median_f0_hz=med))
            res['meetings'][rec] = rows
            if rec in ('IB4002', 'IB4001'):
                print(rec, {k: (round(v['median_f0_hz'] or 0), v['voiced_windows']) for k, v in rows.items()}, flush=True)
    res['sex_f0_mismatches'] = mismatch
    res['note'] = 'flag: F speaker with median F0 < 150 Hz or M speaker with median F0 > 165 Hz'
    print('mismatches', mismatch)
    (OUT / 'f0.json').write_text(json.dumps(res, indent=1) + '\n')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for c in ('frames', 'ib4002', 'refine', 'f0'):
        sub.add_parser(c)
    a = p.parse_args()
    {'frames': cmd_frames, 'ib4002': cmd_ib4002, 'refine': cmd_refine, 'f0': cmd_f0}[a.cmd](a)


if __name__ == '__main__':
    main()
