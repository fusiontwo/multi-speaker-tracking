"""PhaseCoder PAPER-FAITHFUL evaluation of the public 6M encoder: PROTOCOL.md "Registered 2026-12-02 01:59 KST: PhaseCoder
PAPER-FAITHFUL evaluation of the public 6M encoder, RAW and GAIN conditions (before any run of it)".

Everything below implements items 1-12 of that registration; nothing is chosen by score.
  - official 6M encoder (pristine 7db2e47c, checkpoints/v1 + regenerated _METADATA), unmodified loader/features/eval_step,
    reused read-only through recipes/phasecoder_validity_20261130.py (Model) and recipes/phasecoder_trackb_20261130.py;
  - 16 kHz, non-overlapping 4000-sample frames from sample 0 (33 STFT frames under the release STFT), one frame per input;
  - argmax over 38 classes, class 37 = no source, class j -> -180 + 10 j (signed grid; colab grid = labelled diagnostic);
  - two input conditions: RAW (unit full scale, no gain) and GAIN (frozen causal common gain from
    recipes/phasecoder_research_20261130.py, SHA-256 checked, cap 20 dB, per recording from its first frame);
  - LOCATA Task 1/2 (16 + 15 public NAO recordings) and Task 3 (3 + 5), official VAD_benchmark2, research loader;
  - RSL2019 dev (complete archive population) and test (80), read from the verified official archive, WebRTC VAD on MIC1;
  - speech frames: source activity >= 2/3 of the frame (GI-DOAEnet threshold), secondary 50 %; RSL WebRTC mode 0 primary,
    modes 1-3 secondary;
  - primary aggregation: mean over recordings of per-recording metrics; LOCATA = mean of dev and eval; pooled frames secondary.

Subcommands (CPU; run with <env>/bin/python -I -B, CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu):
  infer-locata --label A|B    LOCATA Tasks 1-3, both conditions
  infer-rsl --label A|B       RSL2019 dev + test from the archive (one streaming pass), both conditions
  score                       all metrics from the stored arrays (A, and B where present), A/B equality
  params                      parameter counts of the paper's Small/Medium/Large configurations with the official model code
                              (random initialisation, counting and cost analysis only - no output of these weights is used)
"""
import argparse
import dataclasses
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'recipes'))
import phasecoder_trackb_20261130 as tb      # noqa: E402  read-only reuse
import phasecoder_validity_20261130 as pv    # noqa: E402  read-only reuse (Model, GRIDS, circ)
import phasecoder_research_20261130 as rs    # noqa: E402  read-only reuse (LOCATA loader, frozen causal gain)

ART = tb.ART
OUT = ART / 'outputs/phasecoder-paperfaithful-20261202'
ENVS = {'A': (ART / 'env/phasecoder').resolve(), 'B': (ART / 'env/phasecoder-independent').resolve()}
RSL_TAR = ART / 'data/rsl2019-archive-20261202/RSL2019.tar.gz'
RSL_MD5 = 'dd52ddd1fd51211cbe4919e9ecf7b401'
RSL_SHA = '068678d948cc71eb98fb5ffa2e750ababa3c38ab6a4a64f2d68720d67323a762'
RSL_TEST_META = Path('/home/yereum/baseline-backup-20261125-zHoBz4/snapshot/data_external/rsl2019/RSL2019/test_data')
VAD_DIR = ART / 'tools/rsl-vad'
LOCATA_DIR = ART / 'data/locata'
FRAME, NO_SOURCE = 4000, 37
THRESHOLDS = {'thr2of3': 2.0 / 3.0, 'thr50': 0.5}         # registered item 7: primary 2/3 (GI-DOAEnet), secondary 50 %
PRIMARY_THR, PRIMARY_MODE = 'thr2of3', 0
CONDITIONS = {'raw': (0.0, None), 'gain': (0.0, 20.0)}    # (input offset dB, gain cap dB or None)
FROZEN_SHA = 'e74f9cc1d096bb1f'                             # prefix of frozen-design.json SHA-256 (registration item 10)
RESEARCH_RUNNER_SHA = '4b413cf042c66c5af69c3694e5f237fd76a2a6f9bca15327442f56b6feeac3f5'
PAPER = {  # Table 1, 6M row, and Sec. 4.1 (v2 L331, L364)
    'rsl_dev': dict(MAE=4.33, Acc10=95.54), 'rsl_test': dict(MAE=11.63, Acc10=82.31),
    'locata_t12': dict(MAE=7.44, Acc10=86.96), 'locata_t3': dict(MAE=9.85, Acc10=None)}
pv.MIN_MEM_KB = 12 * 1024 * 1024          # stop if MemAvailable < 12 GiB (directive: keep > 10 GiB)

LOCATA_RECS = ([f'dev/task1/recording{i}' for i in (1, 2, 3)] + [f'dev/task2/recording{i}' for i in (1, 3)] +
               [f'eval/task1/recording{i}' for i in range(1, 14)] + [f'eval/task2/recording{i}' for i in range(1, 14)] +
               [f'dev/task3/recording{i}' for i in (1, 2, 3)] + [f'eval/task3/recording{i}' for i in range(1, 6)])
DEV_RE = re.compile(r'RSL_(100|150)_(\d+)_([FM]\d+)_(\d+)\.wav')
TEST_RE = re.compile(r'test_(100|150)_(\d+)_t([1-4])\.wav')


# ------------------------------------------------------------------------------------------------ utilities
def now_kst():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(timespec='seconds')


def sha256b(b):
    return hashlib.sha256(b).hexdigest()


def ensure_env(label):
    if Path(sys.prefix).resolve() != ENVS[label]:
        raise SystemExit(f'run with {ENVS[label]}/bin/python -I -B for label {label} (got {sys.prefix})')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('JAX_PLATFORMS') == 'cpu'


def receipt(name, extra=None):
    doc = dict(subcommand=name, python=sys.executable, prefix=sys.prefix, argv=sys.argv, kst=now_kst(),
               cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0), runner_sha256=tb.sha256(Path(__file__).resolve()),
               env={k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS', 'OMP_NUM_THREADS', 'XLA_FLAGS')},
               mem_available_kb_start=pv.mem_guard())
    if extra:
        doc.update(extra)
    OUT.mkdir(parents=True, exist_ok=True)
    pv.write_json(OUT / f'command-{name}.json', doc)
    return doc


def check_frozen_gain():
    frozen = json.loads((rs.FROZEN).read_text())
    assert tb.sha256(rs.FROZEN).startswith(FROZEN_SHA), 'frozen-design.json changed'
    assert tb.sha256(Path(rs.__file__).resolve()) == RESEARCH_RUNNER_SHA == frozen['runner_sha256'], 'research runner changed'
    for k, v in frozen['design'].items():
        if k != 'G_max_db':
            assert rs.DESIGN[k] == v, (k, rs.DESIGN[k], v)
    assert frozen['design']['G_max_db'] == CONDITIONS['gain'][1]
    return dict(frozen_design_sha256=tb.sha256(rs.FROZEN), design=frozen['design'])


def apply_conditions(m, x16, emb, batch):
    """x16 (n16, M) float32 at unit full scale -> per condition: posteriors, gains, peaks, clipping (research run_variants
    semantics; frames are the non-overlapping 4000-sample blocks from sample 0)."""
    import numpy as np
    n = len(x16) // FRAME
    out = {}
    for name, (off, cap) in CONDITIONS.items():
        x = (x16 * np.float32(10 ** (off / 20))).astype(np.float32)
        P = rs.frame_powers(x, n)
        g = np.zeros(n) if cap is None else rs.causal_gain_db(P, cap)
        frames = (x[:n * FRAME].reshape(n, FRAME, -1) * (10 ** (g / 20)).astype(np.float32)[:, None, None]).astype(np.float32)
        out[name] = dict(frames=frames, gain_db=g, in_level_dbfs=10 * np.log10(P + 1e-30),
                         peak=np.max(np.abs(frames), axis=(1, 2)) if n else np.zeros(0),
                         clipped=int(np.sum(np.abs(frames) >= 1.0)))
    return out


# ------------------------------------------------------------------------------------------------ LOCATA
def locata_source(rec):
    if rec.split('/')[1] in ('task1', 'task2'):
        return rs.DirSource(LOCATA_DIR)
    if rec.startswith('dev/'):
        return rs.ZipSource(rs.DEV_ZIP)
    return rs.DirSource(rs.HOLD_DIR)


def cmd_infer_locata(args):
    import numpy as np
    ensure_env(args.label)
    rc = receipt(f'infer-locata-{args.label}', dict(frozen=check_frozen_gain()))
    manifest = {r['file']: r['sha256'] for r in json.loads((LOCATA_DIR / 'manifest.json').read_text())}
    target = OUT / args.label / 'locata'
    target.mkdir(parents=True, exist_ok=False)
    m = pv.Model()
    rows = []
    for rec in LOCATA_RECS:
        t0 = time.time()
        src = locata_source(rec)
        x16, truth, vadf, coords, info = rs.load_recording(src, rec)
        if rec.split('/')[1] in ('task1', 'task2'):       # local copy: every file read must equal the manifest hash
            for leaf, h in info['files_sha256'].items():
                assert manifest[f'{rec}/benchmark2/{leaf}'] == h, (rec, leaf)
            info['manifest_checked'] = True
        res = apply_conditions(m, x16, m.embeddings(coords), batch=32)
        arrays = dict(truth=truth, vad_fraction=vadf, mic_coordinates_m=coords)
        for c, r in res.items():
            arrays.update({f'post__{c}': m.run(r['frames'], m.embeddings(coords), batch=32), f'gain__{c}': r['gain_db'],
                           f'peak__{c}': r['peak'], f'inlv__{c}': r['in_level_dbfs']})
        tag = rec.replace('/', '-')
        np.savez(target / f'{tag}.npz', **arrays)
        info.update(tag=tag, npz_sha256=tb.sha256(target / f'{tag}.npz'), clipped={c: r['clipped'] for c, r in res.items()},
                    seconds=round(time.time() - t0, 1))
        rows.append(info)
        print(rec, info['frames'], {c: int((arrays[f'post__{c}'].argmax(1) != NO_SOURCE).sum()) for c in CONDITIONS},
              info['seconds'], flush=True)
    m.check_checkpoint_unchanged()
    pv.write_json(target / 'recordings.json', dict(receipt=rc, state_digest=m.state_digest, recordings=rows))


# ------------------------------------------------------------------------------------------------ RSL2019
def webrtc_counts(mic1_int16, sr, n):
    """Speech decisions per 250 ms window (25 x 10 ms, native rate) for modes 0-3; windows start at sample 0."""
    import numpy as np
    if str(VAD_DIR) not in sys.path:
        sys.path.insert(0, str(VAD_DIR))
    import webrtcvad
    assert sr in (8000, 16000, 32000, 48000), sr
    width = sr // 100
    ch = np.ascontiguousarray(mic1_int16)
    blocks = ch[:len(ch) // width * width].reshape(-1, width)
    counts = np.zeros((n, 4), np.uint8)
    avail = np.zeros(n, np.uint8)
    for mode in range(4):
        vad = webrtcvad.Vad(mode)
        lab = np.array([vad.is_speech(b.tobytes(), sr) for b in blocks[:25 * n]], dtype=bool)
        lab = np.pad(lab, (0, max(0, 25 * n - len(lab))))
        counts[:, mode] = lab.reshape(n, 25).sum(axis=1)
    k = np.arange(25 * n).reshape(n, 25) < len(blocks)
    avail[:] = k.sum(axis=1)
    return counts, avail


def cmd_infer_rsl(args):
    import numpy as np
    from math import gcd
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from phasecoder_rsl_geometry import microphone_positions
    ensure_env(args.label)
    verified = json.loads((RSL_TAR.parent / 'verified.json').read_text())
    assert verified['md5'] == RSL_MD5 and verified['sha256'] == RSL_SHA and RSL_TAR.stat().st_size == verified['bytes']
    rc = receipt(f'infer-rsl-{args.label}', dict(frozen=check_frozen_gain(), archive=verified))
    target = OUT / args.label / 'rsl'
    target.mkdir(parents=True, exist_ok=False)
    coords = microphone_positions(target)                       # recording authors' axes (registered item 3)
    test_meta = {p.name.removesuffix('.riff.json') + '.wav': json.loads(p.read_text())
                 for p in RSL_TEST_META.glob('*.riff.json')}
    assert len(test_meta) == 80
    m = pv.Model()
    emb = m.embeddings(coords)
    store = {k: dict(index=[], buf=[], arrays={c: dict(post=[], gain=[], peak=[], inlv=[]) for c in CONDITIONS},
                     counts=[], avail=[]) for k in ('dev', 'test')}
    other = {}
    unavailable = []

    def flush(split, force=False):
        st = store[split]
        pending = sum(len(b[1]['raw']['frames']) for b in st['buf'])
        if not pending or (pending < args.flush_frames and not force):
            return
        for c in CONDITIONS:
            x = np.concatenate([b[1][c]['frames'] for b in st['buf']])
            post = m.run(x, emb, batch=args.batch)
            st['arrays'][c]['post'].append(post)
            for key, src in (('gain', 'gain_db'), ('peak', 'peak'), ('inlv', 'in_level_dbfs')):
                st['arrays'][c][key].append(np.concatenate([b[1][c][src] for b in st['buf']]))
        st['buf'].clear()

    t0 = time.time()
    seen = 0
    with open(RSL_TAR, 'rb') as fh, tarfile.open(fileobj=fh, mode='r|gz') as tar:
        for member in tar:
            if not member.isfile():
                continue
            leaf = Path(member.name).name
            md, mt = DEV_RE.fullmatch(leaf), TEST_RE.fullmatch(leaf)
            if not (md or mt):
                key = Path(leaf).suffix
                other[key] = other.get(key, 0) + 1
                continue
            raw = tar.extractfile(member).read()
            digest = sha256b(raw)
            split = 'dev' if md else 'test'
            if mt:
                assert test_meta[leaf]['original_sha256'] == digest, leaf
            sr, pcm = wavfile.read(io.BytesIO(raw))
            ch = pcm.shape[1] if pcm.ndim == 2 else 1
            sel = {4: [0, 1, 2, 3], 6: [1, 2, 3, 4]}.get(ch)
            # registered item 3: 4-channel files -> channels 0-3, 6-channel ReSpeaker files -> channels 1-4 (dev and test;
            # run 1 wrongly accepted only 4-channel dev files and is kept as rsl-run1-6ch-dev-excluded)
            if sel is None or pcm.dtype != np.int16 or int(sr) not in (8000, 16000, 32000, 48000):
                unavailable.append(dict(member=member.name, raw_sha256=digest, sample_rate=int(sr), samples=int(len(pcm)),
                                        channels=int(ch), dtype=str(pcm.dtype)))
                continue
            mics = pcm[:, sel]
            x = mics.astype(np.float32) / np.float32(32768.0)          # unit full scale (registered item 10)
            g = gcd(int(sr), 16000)
            x16 = resample_poly(x, 16000 // g, int(sr) // g, axis=0).astype(np.float32)
            n = len(x16) // FRAME
            counts, avail = webrtc_counts(mics[:, 0], int(sr), n)
            res = apply_conditions(m, x16, emb, batch=args.batch)
            meta = dict(member=member.name, raw_sha256=digest, sample_rate=int(sr), samples=int(len(pcm)), channels=int(ch),
                        frames=int(n), clipped={c: res[c]['clipped'] for c in CONDITIONS},
                        distance_cm=int((md or mt)[1]), azimuth_deg=int((md or mt)[2]))
            if md:
                meta.update(speaker=md[3], phrase=int(md[4]))
            else:
                meta.update(test_type=int(mt[3]))
            st = store[split]
            st['index'].append(meta)
            st['counts'].append(counts)
            st['avail'].append(avail)
            st['buf'].append((meta, res))
            flush(split)
            seen += 1
            if seen % 500 == 0:
                print(seen, split, round(time.time() - t0), flush=True)
    for split in ('dev', 'test'):
        flush(split, force=True)
        st = store[split]
        arrays = dict(webrtc_counts=np.concatenate(st['counts']), webrtc_available=np.concatenate(st['avail']),
                      rec_index=np.concatenate([np.full(r['frames'], i, np.int32) for i, r in enumerate(st['index'])]),
                      truth_deg=np.concatenate([np.full(r['frames'], float(r['azimuth_deg'])) for r in st['index']]))
        for c in CONDITIONS:
            for key in ('post', 'gain', 'peak', 'inlv'):
                arrays[f'{key}__{c}'] = np.concatenate(st['arrays'][c][key]) if st['arrays'][c][key] else np.zeros(0)
        assert len(arrays['post__raw']) == len(arrays['rec_index']) == sum(r['frames'] for r in st['index'])
        np.savez(target / f'rsl-{split}.npz', **arrays)
        pv.write_json(target / f'rsl-{split}.json', dict(recordings=st['index'], npz_sha256=tb.sha256(target / f'rsl-{split}.npz')))
    m.check_checkpoint_unchanged()
    pv.write_json(target / 'run.json', dict(receipt=rc, state_digest=m.state_digest, coords=coords.tolist(),
                                            unavailable=unavailable, other_members=other,
                                            dev_members=len(store['dev']['index']), test_members=len(store['test']['index']),
                                            seconds=round(time.time() - t0)))


# ------------------------------------------------------------------------------------------------ metrics
def frame_table(post, truth, act_frac, nonspeech, thr):
    """Per-frame quantities. truth (n, S) deg (NaN unknown), act_frac (n, S) activity fraction, nonspeech (n,) bool."""
    import numpy as np
    active_raw = act_frac >= thr - 1e-12
    known = ~np.isnan(truth)
    speech = active_raw.any(axis=1) & np.all(~active_raw | known, axis=1)
    keep = ~(active_raw.any(axis=1) & ~speech)               # frames with an active source of unknown truth are unscored
    active = active_raw & known
    arg38 = post.argmax(axis=1)
    arg37 = post[:, :NO_SOURCE].argmax(axis=1)
    pred = arg38 != NO_SOURCE
    t = np.nan_to_num(truth)
    out = dict(keep=keep, speech=speech & keep, nonspeech=nonspeech & keep & ~active_raw.any(axis=1), pred=pred,
               n_active=active.sum(axis=1))
    for gname in ('signed', 'colab'):
        deg = pv.GRIDS[gname](arg37)
        e = pv.circ(deg[:, None], t)
        out[f'err_{gname}'] = np.where(active, e, np.inf).min(axis=1)
        out[f'err_any_{gname}'] = np.where(known, e, np.inf).min(axis=1)   # nearest source of the recording (any activity)
    return out


def _sums(F, sel_rec, nrec):
    """Per-recording sums of the counting quantities used by every metric."""
    import numpy as np
    b = lambda w: np.bincount(sel_rec, weights=w.astype(np.float64), minlength=nrec)
    sp, ns, pr = F['speech'], F['nonspeech'], F['pred']
    e = F['err_signed']
    cond = pr & sp
    ec = np.where(cond, e, 0.0)
    det_any = pr & F['keep'] & np.isfinite(F['err_any_signed'])
    s = dict(frames=b(F['keep']), speech=b(sp), nonspeech=b(ns), ambiguous=b(F['keep'] & ~sp & ~ns),
             pred_speech=b(cond), pred_nonspeech=b(pr & ns), cond_err=b(ec), cond_in10=b(cond & (e <= 10)),
             sp_err37=b(np.where(sp, e, 0.0)), sp_in10_37=b(sp & (e <= 10)),
             det_any=b(det_any), det_any_err=b(np.where(det_any, F['err_any_signed'], 0.0)),
             det_any_in10=b(det_any & (F['err_any_signed'] <= 10)),
             cond_err_colab=b(np.where(cond, F['err_colab'], 0.0)), cond_in10_colab=b(cond & (F['err_colab'] <= 10)))
    return s


def _rates(s):
    pct = lambda a, d: (100.0 * a / d) if d else None
    mean = lambda a, d: (a / d) if d else None
    return dict(
        frames=int(s['frames']), speech_frames=int(s['speech']), nonspeech_frames=int(s['nonspeech']),
        ambiguous_frames=int(s['ambiguous']),
        detection_recall_percent=pct(s['pred_speech'], s['speech']),
        localization_coverage_percent=pct(s['pred_speech'], s['speech']),
        detection_precision_percent=pct(s['pred_speech'], s['pred_speech'] + s['pred_nonspeech']),
        no_source_rate_speech_percent=pct(s['speech'] - s['pred_speech'], s['speech']),
        no_source_rate_nonspeech_percent=pct(s['nonspeech'] - s['pred_nonspeech'], s['nonspeech']),
        false_alarm_rate_nonspeech_percent=pct(s['pred_nonspeech'], s['nonspeech']),
        conditional_frames=int(s['pred_speech']),
        conditional_MAE_deg=mean(s['cond_err'], s['pred_speech']),
        conditional_Acc10_percent=pct(s['cond_in10'], s['pred_speech']),
        overall_Acc10_all_speech_percent=pct(s['cond_in10'], s['speech']),
        argmax37_all_speech_MAE_deg=mean(s['sp_err37'], s['speech']),
        argmax37_all_speech_Acc10_percent=pct(s['sp_in10_37'], s['speech']),
        model_detected_frames=int(s['det_any']),
        model_detected_MAE_deg=mean(s['det_any_err'], s['det_any']),
        model_detected_Acc10_percent=pct(s['det_any_in10'], s['det_any']),
        colab_grid_conditional_MAE_deg=mean(s['cond_err_colab'], s['pred_speech']),
        colab_grid_conditional_Acc10_percent=pct(s['cond_in10_colab'], s['pred_speech']))


RECORDING_MEAN_KEYS = ('conditional_MAE_deg', 'conditional_Acc10_percent', 'overall_Acc10_all_speech_percent',
                       'argmax37_all_speech_MAE_deg', 'argmax37_all_speech_Acc10_percent', 'detection_recall_percent',
                       'detection_precision_percent', 'no_source_rate_nonspeech_percent', 'model_detected_MAE_deg',
                       'model_detected_Acc10_percent', 'colab_grid_conditional_MAE_deg', 'colab_grid_conditional_Acc10_percent')


def summarize(F, rec_ids, nrec, mask=None):
    """Pooled frames (secondary) and mean over recordings of per-recording metrics (primary)."""
    import numpy as np
    if mask is not None:
        F = {k: (v & mask if v.dtype == bool and k in ('keep', 'speech', 'nonspeech') else v) for k, v in F.items()}
    s = _sums(F, rec_ids, nrec)
    pooled = _rates({k: float(v.sum()) for k, v in s.items()})
    per = [_rates({k: float(v[i]) for k, v in s.items()}) for i in range(nrec) if s['frames'][i] > 0]
    rec_mean = {}
    for k in RECORDING_MEAN_KEYS:
        vals = [r[k] for r in per if r[k] is not None]
        rec_mean[k] = float(np.mean(vals)) if vals else None
        rec_mean[k + '__recordings'] = len(vals)
    rec_mean['recordings'] = len(per)
    return dict(recording_mean=rec_mean, pooled=pooled)


def gain_stats(gain, peak, speech, nonspeech, cap):
    import numpy as np
    q = lambda v: (dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)),
                        at_cap_percent=(float(100 * np.mean(v >= cap - 1e-9)) if cap is not None else None)) if len(v) else None)
    return dict(gain_db_speech=q(gain[speech]), gain_db_nonspeech=q(gain[nonspeech]),
                max_abs_after_gain=float(np.max(peak)) if len(peak) else None,
                frames_reaching_full_scale=int(np.sum(peak >= 1.0)))


def score_locata(label):
    import numpy as np
    d = OUT / label / 'locata'
    if not (d / 'recordings.json').exists():
        return None
    rows = json.loads((d / 'recordings.json').read_text())['recordings']
    res = {}
    posts = {}
    for thr_name, thr in THRESHOLDS.items():
        for c in CONDITIONS:
            tabs, recs = [], []
            for i, r in enumerate(rows):
                with np.load(d / f"{r['tag']}.npz") as z:
                    post, truth, vadf = z[f'post__{c}'], z['truth'], z['vad_fraction']
                    gain, peak = z[f'gain__{c}'], z[f'peak__{c}']
                posts.setdefault(c, {})[r['recording']] = post
                F = frame_table(post, truth, vadf, (vadf == 0).all(axis=1), thr)
                F['gain'], F['peak'], F['rec'] = gain, peak, np.full(len(post), i)
                tabs.append(F)
                recs.append(r['recording'])
            cat = {k: np.concatenate([t[k] for t in tabs]) for k in tabs[0]}
            nrec = len(rows)
            rid = cat['rec']
            sel = lambda pred: np.array([pred(rec) for rec in recs])[rid]
            groups = {
                'dev_t12': lambda r: r.startswith('dev/') and r.split('/')[1] in ('task1', 'task2'),
                'eval_t12': lambda r: r.startswith('eval/') and r.split('/')[1] in ('task1', 'task2'),
                'all_t12': lambda r: r.split('/')[1] in ('task1', 'task2'),
                'task1': lambda r: r.split('/')[1] == 'task1', 'task2': lambda r: r.split('/')[1] == 'task2',
                'dev_task1': lambda r: r.startswith('dev/task1'), 'eval_task1': lambda r: r.startswith('eval/task1'),
                'dev_task2': lambda r: r.startswith('dev/task2'), 'eval_task2': lambda r: r.startswith('eval/task2'),
                'dev_t3': lambda r: r.startswith('dev/task3'), 'eval_t3': lambda r: r.startswith('eval/task3'),
                'all_t3': lambda r: r.split('/')[1] == 'task3'}
            out = {g: summarize(cat, rid, nrec, sel(p)) for g, p in groups.items()}
            for g in ('all_t12', 'task2', 'all_t3'):
                for k, kmask in (('single_talker', cat['n_active'] == 1), ('overlap_2plus', cat['n_active'] >= 2)):
                    m = sel(groups[g]) & (kmask | ~cat['speech'])
                    out[f'{g}__{k}'] = summarize(cat, rid, nrec, m)
            for base in ('t12', 't3'):
                dv, ev = out[f'dev_{base}'], out[f'eval_{base}']
                out[f'mean_dev_eval_{base}'] = {
                    agg: {k: (None if dv[agg][k] is None or ev[agg][k] is None else 0.5 * (dv[agg][k] + ev[agg][k]))
                          for k in ('conditional_MAE_deg', 'conditional_Acc10_percent', 'overall_Acc10_all_speech_percent',
                                    'argmax37_all_speech_MAE_deg', 'argmax37_all_speech_Acc10_percent',
                                    'detection_recall_percent', 'detection_precision_percent', 'model_detected_MAE_deg',
                                    'model_detected_Acc10_percent', 'colab_grid_conditional_MAE_deg',
                                    'colab_grid_conditional_Acc10_percent')}
                    for agg in ('recording_mean', 'pooled')}
            t12 = sel(groups['all_t12'])
            out['gain_t12'] = gain_stats(cat['gain'][t12], cat['peak'][t12], cat['speech'][t12], cat['nonspeech'][t12],
                                         CONDITIONS[c][1])
            out['clipped_samples_t12'] = int(sum(r['clipped'][c] for r in rows if r['recording'].split('/')[1] != 'task3'))
            out['clipped_samples_t3'] = int(sum(r['clipped'][c] for r in rows if r['recording'].split('/')[1] == 'task3'))
            out['per_recording'] = {rec: summarize(cat, rid, nrec, rid == i)['pooled'] for i, rec in enumerate(recs)}
            res[f'{thr_name}__{c}'] = out
    return res, posts


def score_rsl(label, split):
    import numpy as np
    d = OUT / label / 'rsl'
    if not (d / f'rsl-{split}.npz').exists():
        return None
    idx = json.loads((d / f'rsl-{split}.json').read_text())['recordings']
    z = dict(np.load(d / f'rsl-{split}.npz'))
    nrec = len(idx)
    rid = z['rec_index']
    truth = ((z['truth_deg'] + 180.0) % 360.0 - 180.0)[:, None]
    res, posts = {}, {}
    for c in CONDITIONS:
        posts[c] = z[f'post__{c}']
        for mode in range(4):
            frac = (z['webrtc_counts'][:, mode] / 25.0)[:, None]
            nonspeech = z['webrtc_counts'][:, mode] == 0
            for thr_name, thr in THRESHOLDS.items():
                F = frame_table(z[f'post__{c}'], truth, frac, nonspeech, thr)
                out = dict(all=summarize(F, rid, nrec))
                if split == 'dev':
                    ang = np.array([r['azimuth_deg'] for r in idx])[rid]
                    dist = np.array([r['distance_cm'] for r in idx])[rid]
                    out['angle_mod10_0'] = summarize(F, rid, nrec, ang % 10 == 0)
                    out['angle_mod10_5'] = summarize(F, rid, nrec, ang % 10 == 5)
                    out['distance_100'] = summarize(F, rid, nrec, dist == 100)
                    out['distance_150'] = summarize(F, rid, nrec, dist == 150)
                else:
                    ty = np.array([r['test_type'] for r in idx])[rid]
                    for t in (1, 2, 3, 4):
                        out[f'type{t}'] = summarize(F, rid, nrec, ty == t)
                    out['per_recording'] = {Path(r['member']).name: summarize(F, rid, nrec, rid == i)['pooled']
                                            for i, r in enumerate(idx)}
                if mode == PRIMARY_MODE:
                    out['gain'] = gain_stats(z[f'gain__{c}'], z[f'peak__{c}'], F['speech'], F['nonspeech'], CONDITIONS[c][1])
                    out['clipped_samples'] = int(sum(r['clipped'][c] for r in idx))
                res[f'mode{mode}__{thr_name}__{c}'] = out
    return res, posts


def ab_compare(pa, pb):
    import numpy as np
    out = {}
    for c in CONDITIONS:
        if isinstance(pa[c], dict):
            keys = sorted(set(pa[c]) & set(pb[c]))
            a = np.concatenate([pa[c][k] for k in keys])
            b = np.concatenate([pb[c][k] for k in keys])
        else:
            a, b = pa[c], pb[c]
        out[c] = dict(frames=int(len(a)), shape_equal=a.shape == b.shape,
                      max_abs_posterior_difference=float(np.max(np.abs(a - b))) if a.shape == b.shape and len(a) else None,
                      argmax_differences=int(np.sum(a.argmax(1) != b.argmax(1))) if a.shape == b.shape else None,
                      bit_identical=bool(a.shape == b.shape and np.array_equal(a, b)))
    return out


def cmd_score(args):
    rc = receipt('score')
    result = dict(receipt=rc, registration='PROTOCOL.md "Registered 2026-12-02 01:59 KST: PhaseCoder PAPER-FAITHFUL ..."',
                  paper=PAPER, primary=dict(threshold=PRIMARY_THR, rsl_webrtc_mode=PRIMARY_MODE, aggregation='recording_mean',
                                            reading='conditional (speech frames with a direction)'))
    posts = {}
    for label in ('A', 'B'):
        lo = score_locata(label)
        rd = score_rsl(label, 'dev')
        rt = score_rsl(label, 'test')
        result[label] = dict(locata=lo[0] if lo else None, rsl_dev=rd[0] if rd else None, rsl_test=rt[0] if rt else None)
        posts[label] = dict(locata=lo[1] if lo else None, rsl_dev=rd[1] if rd else None, rsl_test=rt[1] if rt else None)
    result['ab_equality'] = {k: ab_compare(posts['A'][k], posts['B'][k]) for k in ('locata', 'rsl_dev', 'rsl_test')
                             if posts['A'][k] is not None and posts['B'][k] is not None}
    pv.write_json(OUT / 'metrics.json', result)
    print('wrote', OUT / 'metrics.json')


# ------------------------------------------------------------------------------------------------ 1.5M assessment
def cmd_params(args):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    import numpy as np
    rc = receipt('params')
    checkpoint_utils, model_hparams, phasecoder_model, utils = tb.import_official()
    base = model_hparams.HParams()
    configs = {  # paper Appendix 'PhaseCoder Model Configurations' (v2 L1144-1150): embed, heads, FF, blocks, params
        'Small': dict(transformer_embed_dim=256, transformer_num_heads=2, transformer_ff_dim=256, transformer_num_blocks=2,
                      paper_params='1.5M'),
        'Medium': dict(transformer_embed_dim=256, transformer_num_heads=4, transformer_ff_dim=256, transformer_num_blocks=5,
                       paper_params='6M'),
        'Large': dict(transformer_embed_dim=512, transformer_num_heads=8, transformer_ff_dim=2048, transformer_num_blocks=8,
                      paper_params='34M')}
    out = {}
    for name, cfg in configs.items():
        hp = dataclasses.replace(base, **{k: v for k, v in cfg.items() if k.startswith('transformer_')})
        model = phasecoder_model.PhasecoderModel(rngs=nnx.Rngs(params=0), hparams=hp)
        state = nnx.state(model, nnx.Param)
        n = int(sum(np.prod(np.shape(x)) for x in jax.tree_util.tree_leaves(state)))
        row = dict(config={k: v for k, v in cfg.items()}, parameters=n)
        if name in ('Small', 'Medium'):
            costs = {}
            for mics in (3, 4, 8):
                x = jnp.zeros((1, 33, 129, 2 * mics), jnp.float32)   # (batch, frames, bins, [mag x mics, phase x mics])
                coords = np.random.default_rng(0).normal(size=(mics, 3)) * 0.05
                emb = jnp.asarray(phasecoder_model.arbitrary_mic_geometry_embeddings(coords, embedding_dim=hp.transformer_embed_dim))[None]
                graphdef, st = nnx.split(model)

                def fwd(st, x, emb):
                    mdl = nnx.merge(graphdef, st)
                    return mdl(x, emb, False)[0]
                comp = jax.jit(fwd).lower(st, x, emb).compile()
                ca = comp.cost_analysis()
                ca = ca[0] if isinstance(ca, (list, tuple)) else ca
                costs[str(mics)] = dict(forward_flops_per_example=float(ca.get('flops', float('nan'))),
                                        tokens=33 * mics + 1)
            row['xla_cost_analysis_cpu'] = costs
        out[name] = row
        print(name, n, flush=True)
    pv.write_json(OUT / 'params.json', dict(receipt=rc, note='Random initialisation used only to count parameters and FLOPs; '
                                            'no output of these weights is used or reported as a result.', configs=out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('infer-locata', 'infer-rsl'):
        p = sub.add_parser(name)
        p.add_argument('--label', choices=('A', 'B'), required=True)
        p.add_argument('--batch', type=int, default=64)
        p.add_argument('--flush-frames', type=int, default=1024)
    sub.add_parser('score')
    sub.add_parser('params')
    args = ap.parse_args()
    {'infer-locata': cmd_infer_locata, 'infer-rsl': cmd_infer_rsl, 'score': cmd_score, 'params': cmd_params}[args.cmd](args)


if __name__ == '__main__':
    main()
