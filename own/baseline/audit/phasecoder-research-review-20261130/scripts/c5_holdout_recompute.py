"""Independent recomputation of the LOCATA holdout (eval Tasks 3-6, benchmark2) from the raw official files and the stored
per-frame posteriors. Does NOT import the investigator's runner for truth, VAD, gain or metrics.

Per recording:
  - verify raw file SHA-256 against fetched.json and the stored npz SHA-256 against holdout.json;
  - truth: tracker files (required_time / position_array / position_source) checked for identical timestamps; source
    direction from the 8-microphone centroid, rotated into the array frame (R^T), interpolated as a CARTESIAN unit vector
    to the frame centre (mean of first/last 48 kHz sample time of the frame) -> azimuth (a different interpolation path
    from the runner's unwrapped-angle interpolation);
  - VAD fraction per 12000-sample (48 kHz) frame from VAD_benchmark2_<src>.txt;
  - gain: own implementation of the frozen formula from frame powers of resample_poly(x[:, :8], 1, 3);
  - clipping: |y| >= 1 after the gain on the frames fed to the model;
  - metrics: own decoding (38-way argmax, class 37 = no source, signed grid -180 + 10 j) on the STORED posteriors.
Writes out/c5_holdout_recompute.json.
"""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

PKG = Path('/home/yereum/proj/multi-speaker/own/baseline')
OUT = (PKG / '.artifacts').resolve() / 'outputs/phasecoder-research-20261130'
HOLD = OUT / 'locata-eval-holdout'
NPZ = OUT / 'holdout-locata'
RES = PKG / 'audit/phasecoder-research-review-20261130/out/c5_holdout_recompute.json'
FR48, FR16 = 12000, 4000
FROZEN = json.loads((OUT / 'frozen-design.json').read_text())
D = FROZEN['design']


def memcheck():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            kb = int(line.split()[1])
            if kb < 20 * 1024 * 1024:
                raise SystemExit(f'STOP MemAvailable {kb}')
            return kb


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def tab(p):
    return np.genfromtxt(p, names=True)


def my_gain(P):
    n = len(P)
    g = np.zeros(n)
    g[0] = D['G0_db']
    for k in range(1, n):
        past8 = P[max(0, k - D['N_frames']):k]
        past40 = P[max(0, k - D['M_frames']):k]
        L = max(past8.max(), past40.min() * 10 ** (D['D_db'] / 10))
        g[k] = min(max(D['T_dbfs'] - 10 * np.log10(L + 1e-30), D['G_min_db']), D['G_max_db'])
    return g


def decode_metrics(post, truth, active, nonspeech):
    """post (n,38); truth (n,S) deg; active (n,S) bool; nonspeech (n,) bool. Own implementation."""
    speech = active.any(1)
    a38 = post.argmax(1)
    pred = a38 != 37
    deg = -180.0 + 10.0 * post[:, :37].argmax(1)
    diff = np.abs((deg[:, None] - np.nan_to_num(truth) + 180.0) % 360.0 - 180.0)
    err = np.where(active, diff, np.inf).min(1)
    tp = pred & speech
    fa = pred & nonspeech
    s, ns, c = int(speech.sum()), int(nonspeech.sum()), int(tp.sum())
    r = lambda a, b: (100.0 * a / b) if b else None
    return dict(speech_frames=s, nonspeech_frames=ns, detected_speech=c, false_alarms=int(fa.sum()),
                recall=r(c, s), precision=r(c, c + int(fa.sum())), false_alarm_rate=r(int(fa.sum()), ns),
                no_source_rate=r(s - c, s), cond_MAE=(float(err[tp].mean()) if c else None),
                cond_Acc10=r(int((err[tp] <= 10).sum()), c), overall_Acc10=r(int((tp & (err <= 10)).sum()), s),
                sum_err=float(err[tp].sum()), n_acc10=int((tp & (err <= 10)).sum()))


def main():
    fetched = {r['name']: r['sha256'] for r in json.loads((OUT / 'fetched.json').read_text())['files']}
    hold = json.loads((OUT / 'holdout.json').read_text())
    recs = FROZEN['holdout']['locata']
    rec_info = {r['recording']: r for r in hold['recordings']}
    out = dict(recordings={}, frozen_design=D)
    per = {}
    for rec in recs:
        memcheck()
        b = HOLD / rec / 'benchmark2'
        files = sorted(p for p in b.iterdir() if p.is_file())
        sha_ok = all(sha(p) == fetched[f'{rec}/benchmark2/{p.name}'] for p in files)
        npz_path = NPZ / (rec.replace('/', '-') + '.npz')
        npz_ok = sha(npz_path) == rec_info[rec]['npz_sha256']
        z = dict(np.load(npz_path))
        # ---------------- tracker files
        req = tab(b / 'required_time.txt')
        arr = tab(b / 'position_array_benchmark2.txt')
        srcs = sorted(p.name[len('position_source_'):-4] for p in files if p.name.startswith('position_source_'))
        vads = sorted(p.name[len('VAD_benchmark2_'):-4] for p in files if p.name.startswith('VAD_benchmark2_'))
        assert srcs == vads
        tcols = ('year', 'month', 'day', 'hour', 'minute', 'second')
        ts_equal = all(np.array_equal(req[c], arr[c]) for c in tcols)
        R = np.stack([np.stack([arr[f'rotation_{i}{j}'] for j in (1, 2, 3)], -1) for i in (1, 2, 3)], -2)  # (T,3,3) R[t,i,j]
        detR = np.linalg.det(R)
        orth = float(np.max(np.abs(np.einsum('tki,tkj->tij', R, R) - np.eye(3))))
        p = np.stack([arr['x'], arr['y'], arr['z']], -1)
        mw = np.stack([np.stack([arr[f'mic{i}_{c}'] for c in 'xyz'], -1) for i in range(1, 9)], 1)  # (T,8,3)
        ml = np.einsum('tji,tmj->tmi', R, mw - p[:, None])
        rigid = float(np.max(np.abs(ml - ml.mean(0))))
        coords = ml.mean(0)
        cw = mw.mean(1)                                       # world centroid
        thours = req['hour'] * 3600 + req['minute'] * 60 + req['second']
        valid = req['valid_flag'] == 1
        # ---------------- audio + timestamps
        sr, pcm = wavfile.read(b / 'audio_array_benchmark2.wav')
        assert sr == 48000 and pcm.shape[1] == 12
        stamps = np.loadtxt(b / 'audio_array_timestamps_benchmark2.txt', skiprows=1)
        assert len(stamps) == len(pcm)
        ta = stamps[:, 3] * 3600 + stamps[:, 4] * 60 + stamps[:, 5]
        dt = np.diff(ta)
        x16 = resample_poly(pcm[:, :8].astype(np.float64), 1, 3, axis=0).astype(np.float32)
        n = len(x16) // FR16
        centre = 0.5 * (ta[np.arange(n) * FR48] + ta[np.arange(n) * FR48 + FR48 - 1])
        truth = np.full((n, len(srcs)), np.nan)
        vfrac = np.zeros((n, len(srcs)))
        for si, s in enumerate(srcs):
            st = tab(b / f'position_source_{s}.txt')
            assert all(np.array_equal(req[c], st[c]) for c in tcols)
            h = np.stack([st['x'], st['y'], st['z']], -1)
            dl = np.einsum('tji,tj->ti', R, h - cw)            # direction from centroid in array frame
            u = dl / np.linalg.norm(dl[:, :2], axis=1, keepdims=True)
            ok = valid & np.isfinite(u).all(1)
            tt, uu = thours[ok], u[ok]
            tt, idx = np.unique(tt, return_index=True)
            uu = uu[idx]
            ux = np.interp(centre, tt, uu[:, 0])
            uy = np.interp(centre, tt, uu[:, 1])
            az = np.degrees(np.arctan2(uy, ux))
            j = np.clip(np.searchsorted(tt, centre), 1, len(tt) - 1)
            near = np.minimum(np.abs(tt[j] - centre), np.abs(tt[j - 1] - centre))
            unk = (centre < tt[0]) | (centre > tt[-1]) | (near > 0.25)
            truth[:, si] = np.where(unk, np.nan, az)
            v = np.loadtxt(b / f'VAD_benchmark2_{s}.txt', skiprows=1)
            assert len(v) == len(pcm)
            vfrac[:, si] = v[:n * FR48].reshape(n, FR48).mean(1)
        active = (vfrac >= 0.5) & ~np.isnan(truth)
        unknown_active = ((vfrac >= 0.5) & np.isnan(truth)).any(1)
        nonspeech = (vfrac == 0).all(1)
        keep = ~unknown_active
        # ---------------- comparisons with the stored arrays
        st_truth = z['truth']
        both = ~np.isnan(st_truth) & ~np.isnan(truth)
        tdiff = np.abs((st_truth - truth + 180) % 360 - 180)[both]
        cmp = dict(truth_max_abs_diff_deg=float(tdiff.max()) if tdiff.size else None,
                   truth_p99_abs_diff_deg=float(np.percentile(tdiff, 99)) if tdiff.size else None,
                   truth_nan_pattern_equal=bool(np.array_equal(np.isnan(st_truth), np.isnan(truth))),
                   vad_fraction_max_abs_diff=float(np.max(np.abs(z['vad_fraction'] - vfrac))),
                   active_equal=bool(np.array_equal(z['active'], active)),
                   nonspeech_equal=bool(np.array_equal(z['nonspeech'], nonspeech)),
                   keep_equal=bool(np.array_equal(z['keep'], keep)),
                   coords_max_abs_diff_m=float(np.max(np.abs(z['mic_coordinates_m'] - coords))))
        # ---------------- gain / clipping (frozen agc, offsets)
        gains = {}
        for off in (-20, -10, 0, 10, 20):
            x = (x16 * np.float32(10 ** (off / 20))).astype(np.float32)
            P = np.mean(np.square(x[:n * FR16].reshape(n, FR16, -1), dtype=np.float64), axis=(1, 2))
            g = my_gain(P)
            fr = (x[:n * FR16].reshape(n, FR16, -1) * (10 ** (g / 20)).astype(np.float32)[:, None, None]).astype(np.float32)
            clip = int(np.sum(np.abs(fr) >= 1.0))
            clip_plain = int(np.sum(np.abs(x[:n * FR16]) >= 1.0))
            gains[off] = dict(gain_max_abs_diff_db=float(np.max(np.abs(g - z[f'gain__agc_off{off:+d}']))),
                              clipped_agc=clip, clipped_plain=clip_plain,
                              stored_clipped_agc=rec_info[rec]['clipped'][f'agc_off{off:+d}'],
                              stored_clipped_plain=rec_info[rec]['clipped'][f'plain33_off{off:+d}'],
                              speech_gain_median=float(np.median(g[active.any(1)])) if active.any() else None,
                              speech_frames_at_cap_pct=float(100 * np.mean(g[active.any(1)] >= D['G_max_db'] - 1e-9)) if active.any() else None,
                              all_frames_at_cap_pct=float(100 * np.mean(g >= D['G_max_db'] - 1e-9)))
            if off == 0:
                lv = 10 * np.log10(P + 1e-30)
                gains[off]['speech_level_dbfs_median'] = float(np.median(lv[active.any(1)])) if active.any() else None
        # ---------------- metrics on stored posteriors (own truth / VAD), and on stored truth
        metr = {}
        for v in [k[len('post__'):] for k in z if k.startswith('post__')]:
            post = z[f'post__{v}']
            metr[v] = dict(own=decode_metrics(post[keep], truth[keep], active[keep], nonspeech[keep]),
                           stored_truth=decode_metrics(post[z['keep']], st_truth[z['keep']], z['active'][z['keep']],
                                                       z['nonspeech'][z['keep']]))
        per[rec] = dict(post={k[len('post__'):]: z[k] for k in z if k.startswith('post__')}, truth=truth, active=active,
                        nonspeech=nonspeech, keep=keep, st=dict(truth=st_truth, active=z['active'], nonspeech=z['nonspeech'],
                                                                 keep=z['keep']))
        out['recordings'][rec] = dict(raw_sha_ok=sha_ok, npz_sha_ok=npz_ok, frames=n, sources=srcs,
                                      tracker_timestamps_identical=ts_equal, tracker_rows=int(len(req)),
                                      invalid_rows=int((~valid).sum()), detR_min=float(detR.min()), detR_max=float(detR.max()),
                                      R_orthonormal_max_err=orth, rigid_max_dev_m=rigid,
                                      array_moves_m=float(np.max(np.linalg.norm(p - p[0], axis=1))),
                                      array_yaw_range_deg=float(np.ptp(np.degrees(np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))))),
                                      audio_dt_min=float(dt.min()), audio_dt_max=float(dt.max()),
                                      speech_frames=int(active[keep].any(1).sum()), nonspeech_frames=int(nonspeech[keep].sum()),
                                      ambiguous_frames=int((keep & ~active.any(1) & ~nonspeech).sum()),
                                      unknown_active_frames=int(unknown_active.sum()),
                                      compare_with_stored=cmp, gain=gains,
                                      metrics={v: m for v, m in metr.items() if v in ('agc_off+0', 'plain33_off+0')})
        print(rec, n, 'sha', sha_ok, npz_ok, 'ts', ts_equal, 'rigid %.1e' % rigid, 'move %.2f' % out['recordings'][rec]['array_moves_m'],
              'cmp', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in cmp.items()},
              'gain', {o: (round(g['gain_max_abs_diff_db'], 6), g['clipped_agc'], g['stored_clipped_agc']) for o, g in gains.items()},
              flush=True)
        del pcm, stamps, x16
    # ---------------- pooled groups
    groups = {'task3+5': ('task3', 'task5'), 'task4+6': ('task4', 'task6'), 'task3': ('task3',), 'task4': ('task4',),
              'task5': ('task5',), 'task6': ('task6',)}
    pooled = {}
    for gname, tasks in groups.items():
        sel = [r for r in recs if r.split('/')[1] in tasks]
        pooled[gname] = {}
        for v in per[sel[0]]['post']:
            for mode in ('own', 'stored_truth'):
                P, T, A, N = [], [], [], []
                S = max(per[r]['truth'].shape[1] for r in sel)
                for r in sel:
                    q = per[r]
                    if mode == 'own':
                        tr, ac, ns, kp = q['truth'], q['active'], q['nonspeech'], q['keep']
                    else:
                        tr, ac, ns, kp = q['st']['truth'], q['st']['active'], q['st']['nonspeech'], q['st']['keep']
                    pad = S - tr.shape[1]
                    P.append(q['post'][v][kp]); T.append(np.pad(tr[kp], ((0, 0), (0, pad)), constant_values=np.nan))
                    A.append(np.pad(ac[kp], ((0, 0), (0, pad)))); N.append(ns[kp])
                pooled[gname].setdefault(v, {})[mode] = decode_metrics(np.concatenate(P), np.concatenate(T), np.concatenate(A),
                                                                       np.concatenate(N))
        # number of active talkers breakdown for agc_off+0
    # active-talker breakdown in task4+6 (own truth)
    brk = {}
    for v in ('agc_off+0', 'plain33_off+0'):
        for c in (1, 2):
            P, T, A = [], [], []
            for r in [r for r in recs if r.split('/')[1] in ('task4', 'task6')]:
                q = per[r]
                sel = q['keep'] & (q['active'].sum(1) == c)
                S = 2
                P.append(q['post'][v][sel]); T.append(np.pad(q['truth'][sel], ((0, 0), (0, S - q['truth'].shape[1])), constant_values=np.nan))
                A.append(np.pad(q['active'][sel], ((0, 0), (0, S - q['active'].shape[1]))))
            brk[f'{v}|active={c}'] = decode_metrics(np.concatenate(P), np.concatenate(T), np.concatenate(A),
                                                    np.zeros(sum(len(p) for p in P), bool))
    out['pooled'] = pooled
    out['task4+6_by_active_talkers'] = brk
    RES.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print('written', RES)


if __name__ == '__main__':
    main()
