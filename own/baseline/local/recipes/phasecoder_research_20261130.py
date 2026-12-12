"""PhaseCoder research preprocessing: PROTOCOL.md "Registered 2026-11-30 23:03 KST: PHASE 5", items 2-3.

Item 2: search for an official input-scale rule (`scale-search`). Item 3 (only because none exists): ONE causal gain common to
all microphones, fixed on configuration data (synthetic streams + LOCATA dev), frozen, then evaluated once on the holdout
(LOCATA eval Tasks 3-6, benchmark2; fresh synthetic streams). The official encoder is used unmodified (33-frame inputs,
official 38-way decoding, signed grid: the configuration frozen in .artifacts/outputs/phasecoder-validity-20261130).

The gain (frame-synchronous, causal: frame k's gain uses only samples before frame k):
  P_j  = mean square of frame j (4000 samples at 16 kHz, all microphones pooled)
  S_k  = max_{k-N <= j < k} P_j                  running speech-peak level over the preceding N frames
  F_k  = min_{k-M <= j < k} P_j                  running noise floor over the preceding M frames
  L_k  = max(S_k, F_k * 10^(D/10))               level estimate, never below the floor + D dB
  g_k  = clip(T - 10 log10 L_k, G_min, G_max) dB; g_0 = 0 dB (no past samples); one scalar for all microphones of frame k.

Subcommands (.artifacts/env/phasecoder/bin/python -I -B; CPU, JAX_PLATFORMS=cpu):
  scale-search  item 2 findings (official / not, file:line or URL), local lines verified
  inventory     metadata of the official LOCATA eval.zip (HTTP range reads of the zip directory only; no audio)
  config        configuration runs: config streams + LOCATA dev Tasks 1-6; cap selection by the declared rule
  freeze        write frozen-design.json (timestamp, runner/helper SHA-256, parameters, holdout definitions) - once
  fetch         after freeze: the benchmark2 members of eval Tasks 3-6 (HTTP range, CRC-32 checked)
  holdout       after freeze, once: LOCATA eval Tasks 3-6 + the synthetic holdout streams, both configurations
  record        evidence/inputs/phasecoder-research-20261130.json
"""
import argparse
import binascii
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'recipes'))
import phasecoder_trackb_20261130 as tb       # noqa: E402  read-only reuse
import phasecoder_validity_20261130 as pv     # noqa: E402  read-only reuse (Model, frame_metrics, grids)

OUT = tb.ART / 'outputs/phasecoder-research-20261130'
EVIDENCE = PKG / 'evidence/inputs/phasecoder-research-20261130.json'
FROZEN = OUT / 'frozen-design.json'
DEV_ZIP = Path('/home/yereum/proj/multi-speaker/practice/datasets/locata/dev.zip')
EVAL_ZIP_URL = 'https://zenodo.org/records/3630471/files/eval.zip'
HOLD_DIR = OUT / 'locata-eval-holdout'
LOCAL_T3R4 = tb.ART / 'data/phase-locata-task3'
FRAME, NO_SOURCE, DOWN = 4000, 37, 3
UA = 'research-client (read-only)'

# --------------------------------------------------------------------------------------- design (form fixed here)
DESIGN = dict(T_dbfs=-22.0, N_frames=8, M_frames=40, D_db=30.0, G_min_db=-20.0, G0_db=0.0,
              cap_candidates_db=[10.0, 20.0, 30.0, 40.0])
DESIGN_RATIONALE = {
    'form': 'frame-synchronous causal common gain (one scalar per 250 ms frame for all microphones, from frames before it '
            'only): inter-channel level and phase differences are untouched and the gain adds no latency to the model\'s '
            '250 ms block.',
    'T_dbfs': '-22 dBFS: lower edge of the level range valid in ALL four PHASE 4 synthetic scene sets at 33 frames '
              '(no-source <= 5 % and conditional MAE <= 5 deg at -22 and -16 dBFS; phasecoder-validity synthetic.json); '
              'speech frames a few dB below the running peak stay inside the reverberant valid range (-34..-16 dBFS), and '
              'frames up to 6 dB above the past peak stay <= -16 dBFS.',
    'N_frames': '8 frames = 2 s peak window (fixed a priori: spans short inter-word pauses).',
    'M_frames': '40 frames = 10 s noise-floor window (fixed a priori, minimum statistics).',
    'D_db': '30 dB noise-floor guard: the floor is never raised above T - D = -52 dBFS, >= 20 dB below the lowest white-noise '
            'level that produced false alarms in the PHASE 4 non-speech inputs (-20 dBFS; -30 gave none); fixed a priori. '
            'Without it the cap alone lets the floor rise to T whenever the noise floor lies within G_max of T.',
    'G_min_db': '-20 dB attenuation limit (fixed a priori; only loud inputs).',
    'G0_db': '0 dB for the first frame (no past samples).',
    'cap_rule_initial': 'AS FIRST WRITTEN (runner d8d2e955, before the dev run): G_max = the largest candidate in {10, 20, 30, '
                        '40} dB for which, on LOCATA dev (Tasks 1-6, benchmark2), the false-alarm rate on ALL frames without '
                        'speech is not above that of the plain 33-frame configuration and no sample reaches |y| >= 1. It '
                        'selected NO candidate: every cap added 2-3 false alarms (385 non-speech frames: 0.8 % -> 1.3-1.6 %), '
                        'all on frames directly next to a VAD-active frame (VAD boundary / reverberation tail), none on '
                        'frames further from speech.',
    'cap_rule': 'REVISED on dev before any holdout use (select-cap): G_max = the largest candidate in {10, 20, 30, 40} dB with '
                '(a) no false alarm on noise-only frames of LOCATA dev (frames with no VAD-active sample in the frame and at '
                'least one full frame, >= 0.25 s, between them and any VAD-active frame), and (b) no sample with |y| >= 1 '
                'after the gain on LOCATA dev or on the synthetic configuration streams. Localization scores are reported, '
                'never used for the choice.',
}
LEVEL_OFFSETS_DB = [-20, -10, 0, 10, 20]


# --------------------------------------------------------------------------------------- item 2 findings
FINDINGS = [
    dict(id='S1', official=True, source='.artifacts/src/phasecoder-pristine-7db2e47c/phasecoder_jax/utils.py', lines='38-55',
         check=(48, 'mag = jax.numpy.abs(tf_bins)'),
         finding='Feature path: waveform -> jax.scipy.signal.stft (default scaling) -> linear magnitude and phase; no '
                 'normalisation, gain, log or per-frame scaling.', rule=False),
    dict(id='S2', official=True, source='.artifacts/src/phasecoder-pristine-7db2e47c/phasecoder_jax/checkpoint_utils.py',
         lines='95-131', check=(117, 'mic_embeddings = jnp.asarray(mic_embeddings)'),
         finding='eval_step passes the features to the model unchanged.', rule=False),
    dict(id='S3', official=True, source='.artifacts/src/phasecoder-pristine-7db2e47c/phasecoder_jax/phasecoder_model.py',
         lines='229-239', check=(239, 'x = self.proj_layer(x)'),
         finding='The model applies a linear projection to the raw magnitude/phase patches; no input normalisation layer.',
         rule=False),
    dict(id='S4', official=True, source='.artifacts/src/phasecoder-pristine-7db2e47c/colabs/localization_demo_colab.ipynb',
         lines='203, 211, 216, 223-224', check=(224, '# audio = wav_data[:total_samples].astype(np.float32)'),
         finding='Colab: demo source = unit-amplitude sine (-3 dBFS RMS) + 0.01 noise; real-WAV option = scipy wavfile '
                 'samples cast to float32 with no scaling (format-dependent scale). No level rule.', rule=False),
    dict(id='S5', official=True, source='.artifacts/src/phasecoder-pristine-7db2e47c/README.md', lines='57-65',
         check=(65, 'audio = np.random.randn(1, num_samples, num_mics).astype(np.float32)'),
         finding='README example input: unit-variance Gaussian noise (0 dBFS RMS); no level rule.', rule=False),
    dict(id='S6', official=True, source='https://github.com/google-deepmind/phasecoder (API, 2026-11-30) and the full local '
                                        'history .artifacts/src/phasecoder (git log --all)', lines='commits 01cb5f41, 242a4066, '
                                        '64a7202c, 50afe1b5, 7b97c572, 7db2e47c',
         finding='HEAD 7db2e47c (2026-08-03), only branch main, 0 issues/PRs; no data-generation, training or evaluation '
                 'script in any commit; get_mag_phase_features never scaled the waveform in any version.', rule=False),
    dict(id='S7', official=True, source='arXiv 2601.21124v2 LaTeX (.artifacts/docs/phasecoder-v2-source.tar.gz!example_paper.tex)',
         lines='220-221, 269-277, 196, 507',
         finding='Sec. 3.1: STFT magnitude and phase concatenated (no log/normalisation stated). Sec. 3.2: LibriSpeech speech '
                 'convolved with simulated image-source RIRs, no speech level or RIR scaling stated; distractors at SNR -5..15 '
                 'dB; 5 % speech dropout -> silence (no-source training). Fig. 2 shows raw amplitudes about +-0.03. The only '
                 'gain (+10 dB) is for the Gemma transcription input.', rule=False),
    dict(id='S8', official=True, source='arXiv 2601.21124v1 PDF (https://arxiv.org/pdf/2601.21124v1, fetched 2026-11-30; copy '
                                        'docs/phasecoder-v1.pdf)', lines='v1 text lines 166, 293, 342-345, 456, 521',
         finding='Same statements as v2 (33 STFT frames = 250 ms; absence-of-speech class; SNR -5..15 dB; 5 % dropout; '
                 '+10 dB only for Gemma). No input-scale rule.', rule=False),
    dict(id='S9', official=True, source='.artifacts/docs/phasecoder-pmlr.txt (PMLR v306 camera-ready)', lines='147, 425, 533',
         finding='Same statements; no input-scale rule; PMLR record has no supplementary (extras: []).', rule=False),
    dict(id='S10', official=True, source='ICML 2026 poster (.artifacts/docs/phasecoder-icml-poster/poster.png, Google DeepMind)',
         lines='Background panel; Limitations panel',
         finding='Phone-recording waveforms plotted in arbitrary units (+-100 AU); limitations: free-space omnidirectional '
                 'microphones, no baffling/diffraction modelled. No input-scale rule.', rule=False),
    dict(id='S11', official=True, source='ICML 2026 talk transcript (.artifacts/docs/phasecoder-icml-poster/talk.en.vtt)',
         lines='all', finding='No mention of input level or normalisation.', rule=False),
    dict(id='S12', official=True, source='https://openreview.net/forum?id=tU3raVqvYe', lines='-',
         finding='Not readable by an automated client (HTTP 403 challenge, deep-search 2026-11-30); unverified.', rule=None),
    dict(id='S13', official=False, source='web search 2026-11-30 ("PhaseCoder ... normalization input audio")', lines='-',
         finding='No project page, blog or other Google DeepMind material on the encoder or its training data; only arXiv, '
                 'PMLR, ICML pages and third-party summaries. No input-scale rule.', rule=False),
]


# --------------------------------------------------------------------------------------- utilities
def ensure_env():
    if Path(sys.prefix).resolve() != pv.ENV:
        raise SystemExit(f'run with {pv.ENV}/bin/python -I -B')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('JAX_PLATFORMS') == 'cpu'


def runner_sha():
    return tb.sha256(Path(__file__).resolve())


def receipt(name, extra=None):
    doc = dict(subcommand=name, argv=sys.argv, kst=pv.now_kst(), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0), runner_sha256=runner_sha(),
               env={k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS', 'OMP_NUM_THREADS')},
               mem_available_kb_start=pv.mem_guard())
    if extra:
        doc.update(extra)
    pv.write_json(OUT / f'command-{name}.json', doc)
    return doc


def frame_powers(x16, n):
    import numpy as np
    return np.mean(np.square(x16[:n * FRAME].reshape(n, FRAME, -1), dtype=np.float64), axis=(1, 2))


def causal_gain_db(P, cap_db, d=DESIGN, guard=True):
    """g_k from frame powers P_0..P_{k-1} only (see module docstring)."""
    import numpy as np
    n = len(P)
    g = np.full(n, d['G0_db'])
    for k in range(1, n):
        S = np.max(P[max(0, k - d['N_frames']):k])
        L = S
        if guard:
            F = np.min(P[max(0, k - d['M_frames']):k])
            L = max(S, F * 10 ** (d['D_db'] / 10))
        g[k] = np.clip(d['T_dbfs'] - 10 * np.log10(L + 1e-30), d['G_min_db'], cap_db)
    return g


# --------------------------------------------------------------------------------------- LOCATA (Tasks 1-6)
class ZipSource:
    def __init__(self, path):
        self.z = zipfile.ZipFile(path)
        self.label = str(path)

    def names(self, prefix):
        return sorted(n for n in self.z.namelist() if n.startswith(prefix) and not n.endswith('/'))

    def read(self, name):
        return self.z.read(name)


class DirSource:
    def __init__(self, root):
        self.root = Path(root)
        self.label = str(root)

    def names(self, prefix):
        base = self.root / prefix
        return sorted(f'{prefix}{p.name}' for p in base.iterdir() if p.is_file()) if base.exists() else []

    def read(self, name):
        return (self.root / name).read_bytes()


def table(b):
    import numpy as np
    return np.genfromtxt(io.BytesIO(b), names=True)


def tod(t):
    return t['hour'] * 3600.0 + t['minute'] * 60.0 + t['second']


def load_recording(src, rec, starts_16k=None):
    """rec 'eval/task3/recording4'. Returns 16 kHz float32 (n16, 8), per-frame truth (n, S) [deg, NaN = unknown],
    VAD fractions (n, S), frame-centre times, local microphone coordinates, and file hashes."""
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    b = f'{rec}/benchmark2/'
    names = src.names(b)
    raw = {n.removeprefix(b): src.read(n) for n in names if wanted(n)}
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()}
    sr, pcm = wavfile.read(io.BytesIO(raw['audio_array_benchmark2.wav']))
    assert sr == 48000 and pcm.ndim == 2 and pcm.shape[1] == 12, (sr, pcm.shape)
    pcm = pcm.astype(np.float64)
    n48 = pcm.shape[0]
    stamps = np.loadtxt(io.BytesIO(raw['audio_array_timestamps_benchmark2.txt']), skiprows=1)
    assert stamps.shape[0] == n48
    t_audio = stamps[:, 3] * 3600 + stamps[:, 4] * 60 + stamps[:, 5]
    req = table(raw['required_time.txt'])
    t_req = tod(req)
    arr = table(raw['position_array_benchmark2.txt'])
    assert len(arr) == len(req)
    R = np.stack([arr[f'rotation_{i}{j}'] for i in (1, 2, 3) for j in (1, 2, 3)], axis=-1).reshape(-1, 3, 3)
    p = np.column_stack([arr[k] for k in 'xyz'])
    micw = np.stack([np.column_stack([arr[f'mic{i}_{k}'] for k in 'xyz']) for i in range(1, 9)], axis=1)
    micl = np.einsum('tji,tmj->tmi', R, micw - p[:, None, :])
    ok_rows = (req['valid_flag'] == 1) & np.isfinite(micl).all(axis=(1, 2)) & np.isfinite(R).all(axis=(1, 2))
    coords = micl[ok_rows].mean(axis=0)
    rigid = float(np.max(np.abs(micl[ok_rows] - coords)))
    assert rigid < 1e-3, rigid
    cen = micl.mean(axis=1)
    sources = sorted(k.removeprefix('position_source_').removesuffix('.txt') for k in raw if k.startswith('position_source_'))
    vad_names = sorted(k.removeprefix('VAD_benchmark2_').removesuffix('.txt') for k in raw if k.startswith('VAD_benchmark2_'))
    assert sources == vad_names, (sources, vad_names)
    x16 = resample_poly(pcm[:, :8], 1, DOWN, axis=0).astype(np.float32)
    n = len(x16) // FRAME
    assert n * FRAME * DOWN <= n48
    s48 = np.arange(n) * FRAME * DOWN
    if starts_16k is not None:
        s48 = np.asarray(starts_16k, dtype=np.int64) * DOWN
        if np.any(s48 < 0) or np.any(s48 + FRAME * DOWN > n48) or np.any(np.diff(s48) < FRAME * DOWN):
            raise ValueError("Expected complete, ordered, non-overlapping scoring windows")
        n = len(s48)
    centre = 0.5 * (t_audio[s48 + FRAME * DOWN // 2 - 1] + t_audio[s48 + FRAME * DOWN // 2])
    truth, vadf, gap = [], [], []
    for name in sources:
        v = np.loadtxt(io.BytesIO(raw[f'VAD_benchmark2_{name}.txt']), skiprows=1)
        assert v.shape == (n48,)
        if starts_16k is None:
            vadf.append(v[:n * FRAME * DOWN].reshape(n, FRAME * DOWN).mean(axis=1))
        else:
            total = np.r_[0, v.cumsum()]
            vadf.append((total[s48 + FRAME * DOWN] - total[s48]) / (FRAME * DOWN))
        h = np.column_stack([table(raw[f'position_source_{name}.txt'])[k] for k in 'xyz'])
        loc = np.einsum('tji,tj->ti', R, h - p)
        az = np.arctan2(loc[:, 1] - cen[:, 1], loc[:, 0] - cen[:, 0])
        good = ok_rows & np.isfinite(az)
        tt, aa = t_req[good], az[good]
        tt, first = np.unique(tt, return_index=True)                       # duplicate tracker stamps: keep the first
        aa = np.unwrap(aa[first])
        val = np.degrees(np.interp(centre, tt, aa))
        val = (val + 180.0) % 360.0 - 180.0
        near = np.min(np.abs(centre[:, None] - tt[None, :]), axis=1) if len(tt) < 20000 else \
            np.abs(tt[np.clip(np.searchsorted(tt, centre), 0, len(tt) - 1)] - centre)
        unknown = (centre < tt[0]) | (centre > tt[-1]) | (near > 0.25)
        truth.append(np.where(unknown, np.nan, val))
        gap.append(float(np.max(near, initial=0)))
    info = dict(recording=rec, source=src.label, frames=int(n), sources=sources, rigid_geometry_max_dev_m=rigid,
                tracker_rows=int(len(req)), invalid_tracker_rows=int(np.sum(req['valid_flag'] != 1)),
                max_centre_to_tracker_s=max(gap), audio_max_abs=float(np.max(np.abs(pcm[:, :8]))), files_sha256=hashes)
    return x16, np.stack(truth, axis=1), np.stack(vadf, axis=1), coords, info


def frame_sets(truth, vadf):
    """speech: some source >= 50 % VAD and every such source has a known truth; nonspeech: no VAD sample at all."""
    import numpy as np
    active = vadf >= 0.5
    known = ~np.isnan(truth)
    speech = active.any(axis=1) & np.all(~active | known, axis=1)
    nonspeech = (vadf == 0).all(axis=1)
    usable = speech | nonspeech | ~(active.any(axis=1))         # ambiguous frames kept (they enter no rate)
    unknown_truth = active.any(axis=1) & ~speech
    return active & known, nonspeech, usable & ~unknown_truth, unknown_truth


def run_variants(m, x16, coords, variants, batch=1):
    """variants {name: (offset_db, cap or None)} -> posteriors, gains, clipping per variant."""
    import numpy as np
    n = len(x16) // FRAME
    emb = m.embeddings(coords)
    out = {}
    for name, (off, cap) in variants.items():
        x = (x16 * np.float32(10 ** (off / 20))).astype(np.float32)
        P = frame_powers(x, n)
        g = np.zeros(n) if cap is None else causal_gain_db(P, cap)
        frames = x[:n * FRAME].reshape(n, FRAME, -1) * (10 ** (g / 20)).astype(np.float32)[:, None, None]
        frames = frames.astype(np.float32)
        peak = np.max(np.abs(frames), axis=(1, 2))
        post = m.run(frames, emb, batch=batch)
        out[name] = dict(post=post, gain_db=g, in_level_dbfs=10 * np.log10(P + 1e-30),
                         out_level_dbfs=10 * np.log10(np.mean(np.square(frames, dtype=np.float64), axis=(1, 2)) + 1e-30),
                         peak=peak, clipped_samples=int(np.sum(np.abs(frames) >= 1.0)))
    return out


def summarize(post, truth, active, nonspeech, keep, gain, peak, clipped, in_lv, out_lv):
    import numpy as np
    t = np.nan_to_num(truth[keep])
    mt = pv.frame_metrics(post[keep], t, active[keep], nonspeech[keep], grid='signed')
    sp = active[keep].any(axis=1)
    ns = nonspeech[keep]
    mt['false_alarm_rate_nonspeech_percent'] = (None if mt['no_source_rate_nonspeech_percent'] is None
                                                else 100.0 - mt['no_source_rate_nonspeech_percent'])
    mt['clipped_samples'] = int(clipped)
    mt['max_abs_after_gain'] = float(np.max(peak)) if len(peak) else None
    q = lambda v: (dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)),
                        max=float(np.max(v))) if len(v) else None)
    mt['gain_db_speech'] = q(gain[keep][sp])
    mt['gain_db_nonspeech'] = q(gain[keep][ns])
    mt['level_in_dbfs_speech'] = q(in_lv[keep][sp])
    mt['level_out_dbfs_speech'] = q(out_lv[keep][sp])
    mt['level_out_dbfs_nonspeech'] = q(out_lv[keep][ns])
    na = active[keep].sum(axis=1)
    by = {}
    for c in (1, 2, 3):
        sel = (na == c) if c < 3 else (na >= 3)
        if sel.any():
            sub = pv.frame_metrics(post[keep][sel], t[sel], active[keep][sel], np.zeros(int(sel.sum()), bool), grid='signed')
            by['1' if c == 1 else ('2' if c == 2 else '3+')] = {k: sub[k] for k in (
                'speech_frames', 'no_source_rate_speech_percent', 'detection_recall_percent', 'conditional_frames',
                'conditional_MAE_deg', 'conditional_Acc10_percent', 'overall_Acc10_percent')}
    mt['by_active_talkers'] = by
    return mt


def pooled(rows, names):
    """Concatenate stored per-recording arrays and summarize per variant."""
    import numpy as np
    res = {}
    for v in names:
        cat = lambda k: np.concatenate([r['arrays'][k] for r in rows]) if rows else np.zeros(0)
        S = max(r['arrays']['truth'].shape[1] for r in rows)
        pad = lambda a, val: np.pad(a, ((0, 0), (0, S - a.shape[1])), constant_values=val)
        truth = np.concatenate([pad(r['arrays']['truth'], np.nan) for r in rows])
        active = np.concatenate([pad(r['arrays']['active'], False) for r in rows])
        res[v] = summarize(cat(f'post__{v}'), truth, active, cat('nonspeech'), cat('keep'), cat(f'gain__{v}'),
                           cat(f'peak__{v}'), sum(r['clipped'][v] for r in rows), cat(f'inlv__{v}'), cat(f'outlv__{v}'))
    return res


def locata_run(m, src, recs, variants, target):
    import numpy as np
    target.mkdir(parents=True, exist_ok=False)
    rows = []
    for rec in recs:
        pv.mem_guard()
        x16, truth, vadf, coords, info = load_recording(src, rec)
        active, nonspeech, keep, unknown = frame_sets(truth, vadf)
        res = run_variants(m, x16, coords, variants)
        arrays = dict(truth=truth, vad_fraction=vadf, active=active, nonspeech=nonspeech, keep=keep, unknown_truth=unknown,
                      mic_coordinates_m=coords)
        for v, r in res.items():
            arrays.update({f'post__{v}': r['post'], f'gain__{v}': r['gain_db'], f'peak__{v}': r['peak'],
                           f'inlv__{v}': r['in_level_dbfs'], f'outlv__{v}': r['out_level_dbfs']})
        tag = rec.replace('/', '-')
        np.savez(target / f'{tag}.npz', **arrays)
        info.update(tag=tag, npz_sha256=tb.sha256(target / f'{tag}.npz'), unknown_truth_frames=int(unknown.sum()),
                    clipped={v: r['clipped_samples'] for v, r in res.items()})
        rows.append(dict(info=info, arrays=arrays, clipped={v: r['clipped_samples'] for v, r in res.items()}))
        print(rec, info['frames'], {v: int((r['post'].argmax(1) != NO_SOURCE).sum()) for v, r in res.items()}, flush=True)
    return rows


def group_metrics(rows, names, groups):
    out = {}
    for gname, pred in groups.items():
        sel = [r for r in rows if pred(r['info']['recording'])]
        if sel:
            out[gname] = dict(recordings=[r['info']['recording'] for r in sel], metrics=pooled(sel, names))
    out['per_recording'] = {r['info']['recording']: pooled([r], names) for r in rows}
    return out


# --------------------------------------------------------------------------------------- synthetic streams
def synth_run(m, directory, variants):
    import numpy as np
    meta = json.loads((directory / 'streams.json').read_text())
    rows = []
    for st in meta['streams']:
        pv.mem_guard()
        assert tb.sha256(directory / st['file']) == st['sha256']
        with np.load(directory / st['file']) as z:
            audio, mask, seg, az, coords = z['audio'], z['mask'], z['segment'], z['azimuth_deg'], z['mic_coordinates_m']
        n = len(audio) // FRAME
        frac = mask[:n * FRAME].reshape(n, FRAME).mean(axis=1)
        sg = seg[:n * FRAME].reshape(n, FRAME)
        seg_of = np.array([np.bincount(s[s >= 0]).argmax() if (s >= 0).any() else -1 for s in sg])
        truth = np.where(seg_of >= 0, az[np.clip(seg_of, 0, None)], np.nan)[:, None]
        active = (frac >= 0.5)[:, None] & ~np.isnan(truth)
        nonspeech = frac == 0
        keep = np.ones(n, bool)
        res = run_variants(m, audio, coords, variants, batch=32)
        arrays = dict(truth=truth, active=active, nonspeech=nonspeech, keep=keep)
        for v, r in res.items():
            arrays.update({f'post__{v}': r['post'], f'gain__{v}': r['gain_db'], f'peak__{v}': r['peak'],
                           f'inlv__{v}': r['in_level_dbfs'], f'outlv__{v}': r['out_level_dbfs']})
        rows.append(dict(info=dict(recording=st['file'], geometry=st['geometry'], level_dbfs=st['level_dbfs'],
                                   snr_db=st['snr_db'], mics=st['mics'], rt60_s=st['rt60_s']),
                         arrays=arrays, clipped={v: r['clipped_samples'] for v, r in res.items()}))
    return meta, rows


def synth_groups(rows, names):
    out = dict(all=pooled(rows, names))
    for key in ('geometry', 'level_dbfs', 'snr_db'):
        for val in sorted({r['info'][key] for r in rows}, key=str):
            out[f'{key}={val}'] = pooled([r for r in rows if r['info'][key] == val], names)
    return out


# --------------------------------------------------------------------------------------- subcommands
def cmd_scale_search(args):
    rc = receipt('scale-search')
    rows = []
    for f in FINDINGS:
        row = dict(f)
        if 'check' in f:
            line, text = f['check']
            path = PKG / f['source']
            got = path.read_text().splitlines()[line - 1]
            row['verified_line'] = dict(line=line, text=text, present=text in got, file_sha256=tb.sha256(path))
            assert text in got, (f['id'], got)
        rows.append(row)
    v1 = OUT / 'docs/phasecoder-v1.pdf'
    doc = dict(receipt=rc, question='Is there an official rule that sets the waveform scale fed to the PhaseCoder encoder?',
               findings=rows, v1_pdf=dict(file=pv.rel(v1), sha256=tb.sha256(v1)) if v1.exists() else None,
               conclusion='NO official input-scale rule exists in the code, colab, README, repository history, paper (v1, v2, '
                          'PMLR), poster or talk; the OpenReview forum is unreadable (unverified). Item 3 applies.',
               rule_found=False)
    pv.write_json(OUT / 'scale-search.json', doc)
    print(doc['conclusion'])


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file via HTTP Range requests (zip directory reads, member reads)."""

    def __init__(self, url, size):
        self.url, self.size, self.pos, self.requests, self.bytes = url, size, 0, 0, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{self.pos + n - 1}', 'User-Agent': UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            assert r.status == 206, r.status
            data = r.read()
        assert len(data) == n
        self.pos += n
        self.requests += 1
        self.bytes += n
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def remote_zip():
    req = urllib.request.Request(EVAL_ZIP_URL, method='HEAD', headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers['Content-Length'])
    f = HTTPRangeFile(EVAL_ZIP_URL, size)
    return zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16)), f, size


WANT = ('audio_array_benchmark2.wav', 'audio_array_timestamps_benchmark2.txt', 'position_array_benchmark2.txt',
        'required_time.txt')


def wanted(name):
    leaf = name.split('/')[-1]
    return leaf in WANT or leaf.startswith(('position_source_', 'VAD_benchmark2_'))


def cmd_inventory(args):
    rc = receipt('inventory')
    z, f, size = remote_zip()
    rows = [dict(name=i.filename, size=i.file_size, compressed=i.compress_size, crc32=f'{i.CRC:08x}', offset=i.header_offset)
            for i in z.infolist() if '/benchmark2/' in i.filename and i.filename.split('/')[1] in ('task3', 'task4', 'task5', 'task6')
            and wanted(i.filename)]
    recs = sorted({'/'.join(r['name'].split('/')[:3]) for r in rows}, key=lambda s: (s.split('/')[1], int(s.split('/')[2][9:])))
    local = sorted(str(p.relative_to(LOCAL_T3R4)).removesuffix('/benchmark2/audio_array_benchmark2.wav')
                   for p in LOCAL_T3R4.rglob('audio_array_benchmark2.wav'))
    exposure = {}
    for d in sorted((tb.ART / 'outputs').glob('phase*')):
        hits = set()
        for p in d.rglob('*.json'):
            try:
                txt = p.read_text()
            except Exception:
                continue
            for r in recs:
                if r in txt:
                    hits.add(r)
        if hits:
            exposure[d.name] = sorted(hits)
    doc = dict(receipt=rc, url=EVAL_ZIP_URL, zip_bytes=size, range_requests=f.requests, bytes_read=f.bytes,
               members=rows, recordings=recs, members_bytes=sum(r['size'] for r in rows),
               members_compressed_bytes=sum(r['compressed'] for r in rows),
               local_audio_already_present=local,
               earlier_phasecoder_exposure=exposure,
               exposure_note='folders under .artifacts/outputs/phase* whose JSON names a holdout recording (earlier '
                             'PhaseCoder runs, near-release runtime 14cf4db2, native level, no gain; none set an input level)')
    pv.write_json(OUT / 'inventory.json', doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ('members', 'receipt')}, indent=1))


def dev_sources():
    local = DirSource(tb.DATA)
    devzip = ZipSource(DEV_ZIP)
    recs = [(local, f'dev/task{t}/recording{r}') for t, r in ((1, 1), (1, 2), (1, 3), (2, 1), (2, 3))]
    for t in (3, 4, 5, 6):
        for r in sorted({n.split('/')[2] for n in devzip.z.namelist() if n.startswith(f'dev/task{t}/') and '/benchmark2/' in n}):
            recs.append((devzip, f'dev/task{t}/{r}'))
    return recs


def cmd_config(args):
    rc = receipt('config', dict(dev_zip=str(DEV_ZIP), dev_zip_bytes=DEV_ZIP.stat().st_size))
    m = pv.Model()
    variants = {'plain33': (0, None)}
    variants.update({f'agc_cap{int(c)}': (0, c) for c in DESIGN['cap_candidates_db']})
    # ablation for the noise-floor guard (configuration only)
    import numpy as np  # noqa: F401
    rows = []
    target = OUT / 'config-locata-dev'
    target.mkdir(parents=True, exist_ok=False)
    for src, rec in dev_sources():
        r = locata_run(m, src, [rec], variants, target / rec.replace('/', '-'))
        rows += r
    names = list(variants)
    groups = {'dev/all': lambda s: True, 'dev/task1-2': lambda s: '/task1/' in s or '/task2/' in s,
              'dev/task3+5': lambda s: '/task3/' in s or '/task5/' in s, 'dev/task4+6': lambda s: '/task4/' in s or '/task6/' in s}
    for t in range(1, 7):
        groups[f'dev/task{t}'] = (lambda tt: (lambda s: f'/task{tt}/' in s))(t)
    dev = group_metrics(rows, names, groups)
    # synthetic configuration streams, with the guard ablation (cap-only form) for noise amplification
    meta, srows = synth_run(m, OUT / 'synthetic-config', variants)
    syn = synth_groups(srows, names)
    abl_vars = {f'capOnly_cap{int(c)}': c for c in DESIGN['cap_candidates_db']}
    abl = {}
    for name, cap in abl_vars.items():
        tot_ns = fa = clip = 0
        for st in meta['streams']:
            with np.load(OUT / 'synthetic-config' / st['file']) as z:
                audio, mask, coords = z['audio'], z['mask'], z['mic_coordinates_m']
            n = len(audio) // FRAME
            frac = mask[:n * FRAME].reshape(n, FRAME).mean(axis=1)
            P = frame_powers(audio, n)
            g = causal_gain_db(P, cap, guard=False)
            fr = (audio[:n * FRAME].reshape(n, FRAME, -1) * (10 ** (g / 20)).astype(np.float32)[:, None, None]).astype(np.float32)
            ns = frac == 0
            post = m.run(fr[ns], m.embeddings(coords), batch=32) if ns.any() else np.zeros((0, 38))
            tot_ns += int(ns.sum()); fa += int((post.argmax(1) != NO_SOURCE).sum()); clip += int(np.sum(np.abs(fr) >= 1.0))
        abl[name] = dict(nonspeech_frames=tot_ns, false_alarms=fa, false_alarm_rate_percent=100.0 * fa / max(tot_ns, 1),
                         clipped_samples=clip)
    m.check_checkpoint_unchanged()
    # cap rule (declared in DESIGN_RATIONALE): dev FA not above plain33, zero clipping on dev
    base = dev['dev/all']['metrics']['plain33']
    ok = []
    for c in DESIGN['cap_candidates_db']:
        mm = dev['dev/all']['metrics'][f'agc_cap{int(c)}']
        if (mm['false_alarm_rate_nonspeech_percent'] <= base['false_alarm_rate_nonspeech_percent'] and mm['clipped_samples'] == 0):
            ok.append(c)
    chosen = max(ok) if ok else None
    doc = dict(receipt=rc, design=DESIGN, rationale=DESIGN_RATIONALE, variants=variants,
               dev_recordings=[r['info'] for r in rows], dev=dev,
               synthetic_config=dict(meta=meta, groups=syn, per_stream={r['info']['recording']: dict(r['info'], clipped=r['clipped']) for r in srows}),
               guard_ablation_synthetic_config_cap_only=abl,
               cap_rule_candidates_passing=ok, chosen_cap_db=chosen)
    pv.write_json(OUT / 'config.json', doc)
    f = lambda v: '-' if v is None else f'{v:.1f}'
    for g in ('dev/all', 'dev/task1-2', 'dev/task3+5', 'dev/task4+6'):
        for v in names:
            mm = dev[g]['metrics'][v]
            print(g, v, 'nosrc', f(mm['no_source_rate_speech_percent']), 'FA', f(mm['false_alarm_rate_nonspeech_percent']),
                  'prec', f(mm['detection_precision_percent']), 'rec', f(mm['detection_recall_percent']),
                  'cMAE', f(mm['conditional_MAE_deg']), 'cAcc', f(mm['conditional_Acc10_percent']),
                  'oAcc', f(mm['overall_Acc10_percent']), 'clip', mm['clipped_samples'], 'n', mm['speech_frames'], mm['nonspeech_frames'])
    for v in names:
        mm = syn['all'][v]
        print('synthetic-config', v, 'nosrc', f(mm['no_source_rate_speech_percent']), 'FA', f(mm['false_alarm_rate_nonspeech_percent']),
              'cMAE', f(mm['conditional_MAE_deg']), 'oAcc', f(mm['overall_Acc10_percent']), 'clip', mm['clipped_samples'])
    print('ablation', json.dumps(abl))
    print('cap candidates passing', ok, 'chosen', chosen)


def cmd_select_cap(args):
    """Revised cap rule (DESIGN_RATIONALE['cap_rule']) applied to the stored configuration outputs."""
    import numpy as np
    rc = receipt('select-cap')
    cfg = json.loads((OUT / 'config.json').read_text())
    rows = {}
    for c in DESIGN['cap_candidates_db']:
        v = f'agc_cap{int(c)}'
        noise_only = fa_noise = fa_adjacent = 0
        for f in sorted((OUT / 'config-locata-dev').glob('*/*.npz')):
            with np.load(f) as z:
                vad, ns = z['vad_fraction'], z['nonspeech']
                n = len(ns)
                idx = np.flatnonzero((vad > 0).any(axis=1))
                dist = np.array([np.min(np.abs(idx - k)) if len(idx) else n for k in range(n)])
                fa = ns & (z[f'post__{v}'].argmax(1) != NO_SOURCE)
                only = ns & (dist >= 2)
                noise_only += int(only.sum()); fa_noise += int((fa & only).sum()); fa_adjacent += int((fa & ~only).sum())
        clip_dev = cfg['dev']['dev/all']['metrics'][v]['clipped_samples']
        clip_syn = cfg['synthetic_config']['groups']['all'][v]['clipped_samples']
        rows[v] = dict(cap_db=c, dev_noise_only_frames=noise_only, dev_false_alarms_noise_only=fa_noise,
                       dev_false_alarms_next_to_speech=fa_adjacent, dev_clipped_samples=clip_dev,
                       synthetic_config_clipped_samples=clip_syn,
                       passes=(fa_noise == 0 and clip_dev == 0 and clip_syn == 0))
    passing = [r['cap_db'] for r in rows.values() if r['passes']]
    doc = dict(receipt=rc, rule=DESIGN_RATIONALE['cap_rule'], rule_initial=DESIGN_RATIONALE['cap_rule_initial'],
               config_json_sha256=tb.sha256(OUT / 'config.json'), config_runner_sha256=cfg['receipt']['runner_sha256'],
               candidates=rows, passing=passing, chosen_cap_db=max(passing) if passing else None)
    pv.write_json(OUT / 'cap-selection.json', doc)
    print(json.dumps(rows, indent=1), 'chosen', doc['chosen_cap_db'])


def cmd_freeze(args):
    if FROZEN.exists():
        raise SystemExit('already frozen')
    cfg = json.loads((OUT / 'config.json').read_text())
    inv = json.loads((OUT / 'inventory.json').read_text())
    settings = Path(args.holdout_settings)
    assert settings.parent == OUT and not (OUT / 'synthetic-holdout').exists()
    capsel = json.loads((OUT / 'cap-selection.json').read_text())
    assert capsel['chosen_cap_db'] is not None and capsel['config_json_sha256'] == tb.sha256(OUT / 'config.json')
    design = dict(DESIGN, G_max_db=capsel['chosen_cap_db'])
    design.pop('cap_candidates_db')
    doc = dict(frozen_at_kst=pv.now_kst(), frozen_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               runner_sha256=runner_sha(), scenes_helper_sha256=tb.sha256(PKG / 'recipes/phasecoder_research_scenes.py'),
               config_json_sha256=tb.sha256(OUT / 'config.json'), cap_selection_sha256=tb.sha256(OUT / 'cap-selection.json'),
               design=design, rationale=DESIGN_RATIONALE,
               encoder_configuration='33-frame (4000-sample) non-overlapping inputs, official 38-way decoding (class 37 = no '
                                     'source), signed grid -180 + 10 j, LOCATA NAO microphones 1-8 in the array frame, batch 1 '
                                     '(LOCATA) / 32 (synthetic); frozen 2026-11-30 22:36 in phasecoder-validity-20261130',
               holdout=dict(locata=inv['recordings'], locata_source=EVAL_ZIP_URL,
                            criteria_tasks=['task3', 'task5'], characteristics_tasks=['task4', 'task6'],
                            truth='official per-timestamp positions (array pose and source), local azimuth about the '
                                  'microphone centroid, unwrapped and linearly interpolated to each frame centre on the array '
                                  'clock; frames whose centre is > 0.25 s from a valid tracker row are unscored',
                            synthetic_settings=dict(file=pv.rel(settings), sha256=tb.sha256(settings),
                                                    content=json.loads(settings.read_text()))),
               variants={'plain33': 'no gain', 'agc': f"causal common gain, G_max {capsel['chosen_cap_db']} dB"},
               level_sensitivity_offsets_db=LEVEL_OFFSETS_DB,
               criteria='PROTOCOL.md PHASE 5 item 3 (single active talker, speech frames >= 50 % VAD): recall (= coverage) >= '
                        '0.80; precision >= 0.90; false-alarm rate on frames without speech <= 0.10; conditional MAE <= 12 deg '
                        'and conditional Acc@10 >= 0.70; overall Acc@10 >= 0.60; no clipped samples after the gain',
               exposure=inv['earlier_phasecoder_exposure'])
    pv.write_json(FROZEN, doc)
    print(json.dumps({k: doc[k] for k in ('frozen_at_kst', 'runner_sha256', 'design')}, indent=1))


def cmd_fetch(args):
    frozen = json.loads(FROZEN.read_text())
    assert frozen['runner_sha256'] == runner_sha()
    rc = receipt('fetch')
    inv = json.loads((OUT / 'inventory.json').read_text())
    z, f, _ = remote_zip()
    HOLD_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    by = {i.filename: i for i in z.infolist()}
    for mrow in inv['members']:
        dest = HOLD_DIR / mrow['name']
        info = by[mrow['name']]
        assert f'{info.CRC:08x}' == mrow['crc32']
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(info)                                         # zipfile checks the CRC-32
            assert f'{binascii.crc32(data) & 0xffffffff:08x}' == mrow['crc32']
            tmp = dest.with_suffix(dest.suffix + '.part')
            tmp.write_bytes(data)
            tmp.rename(dest)
        rows.append(dict(name=mrow['name'], bytes=dest.stat().st_size, crc32=mrow['crc32'], sha256=tb.sha256(dest)))
        print(mrow['name'], dest.stat().st_size, flush=True)
    pv.write_json(OUT / 'fetched.json', dict(receipt=rc, url=EVAL_ZIP_URL, range_requests=f.requests, bytes_read=f.bytes,
                                             files=rows))


def cmd_holdout(args):
    frozen = json.loads(FROZEN.read_text())
    assert frozen['runner_sha256'] == runner_sha(), 'runner changed after freeze'
    assert not (OUT / 'holdout.json').exists() and not (OUT / 'holdout-locata').exists(), 'holdout already used'
    sdir = OUT / 'synthetic-holdout'
    smeta = json.loads((sdir / 'streams.json').read_text())
    assert smeta['settings_sha256'] == frozen['holdout']['synthetic_settings']['sha256']
    assert smeta['generator_sha256'] == frozen['scenes_helper_sha256']
    fetched = json.loads((OUT / 'fetched.json').read_text())
    for r in fetched['files']:
        assert tb.sha256(HOLD_DIR / r['name']) == r['sha256']
    rc = receipt('holdout', dict(frozen_sha256=tb.sha256(FROZEN)))
    cap = frozen['design']['G_max_db']
    assert DESIGN['T_dbfs'] == frozen['design']['T_dbfs'] and DESIGN['D_db'] == frozen['design']['D_db']
    m = pv.Model()
    variants = {}
    for off in LEVEL_OFFSETS_DB:
        variants[f'plain33_off{off:+d}'] = (off, None)
        variants[f'agc_off{off:+d}'] = (off, cap)
    rows = locata_run(m, DirSource(HOLD_DIR), frozen['holdout']['locata'], variants, OUT / 'holdout-locata')
    names = list(variants)
    groups = {'eval/task3+5 (criteria)': lambda s: '/task3/' in s or '/task5/' in s,
              'eval/task4+6 (multi-talker)': lambda s: '/task4/' in s or '/task6/' in s}
    for t in (3, 4, 5, 6):
        groups[f'eval/task{t}'] = (lambda tt: (lambda s: f'/task{tt}/' in s))(t)
    loc = group_metrics(rows, names, groups)
    sv = {'plain33': (0, None), 'agc': (0, cap)}
    _, srows = synth_run(m, sdir, sv)
    syn = synth_groups(srows, list(sv))
    m.check_checkpoint_unchanged()
    crit = lambda mm: dict(
        recall=(mm['detection_recall_percent'] is not None and mm['detection_recall_percent'] >= 80.0),
        precision=(mm['detection_precision_percent'] is not None and mm['detection_precision_percent'] >= 90.0),
        false_alarm=(mm['false_alarm_rate_nonspeech_percent'] is not None and mm['false_alarm_rate_nonspeech_percent'] <= 10.0),
        conditional_MAE=(mm['conditional_MAE_deg'] is not None and mm['conditional_MAE_deg'] <= 12.0),
        conditional_Acc10=(mm['conditional_Acc10_percent'] is not None and mm['conditional_Acc10_percent'] >= 70.0),
        overall_Acc10=(mm['overall_Acc10_percent'] is not None and mm['overall_Acc10_percent'] >= 60.0),
        no_clipping=mm['clipped_samples'] == 0)
    verdicts = {}
    for g in ('eval/task3+5 (criteria)', 'eval/task4+6 (multi-talker)'):
        if g in loc:
            verdicts[g] = {v: crit(loc[g]['metrics'][v]) for v in ('plain33_off+0', 'agc_off+0')}
    verdicts['synthetic-holdout'] = {v: crit(syn['all'][v]) for v in sv}
    doc = dict(receipt=rc, frozen=frozen, recordings=[r['info'] for r in rows], locata=loc,
               synthetic=dict(groups=syn, per_stream={r['info']['recording']: dict(r['info'], clipped=r['clipped']) for r in srows}),
               criteria_verdicts=verdicts)
    pv.write_json(OUT / 'holdout.json', doc)
    f = lambda v: '-' if v is None else f'{v:.1f}'
    for g in list(groups):
        if g not in loc:
            continue
        for v in names:
            mm = loc[g]['metrics'][v]
            print(g, v, 'nosrc', f(mm['no_source_rate_speech_percent']), 'FA', f(mm['false_alarm_rate_nonspeech_percent']),
                  'prec', f(mm['detection_precision_percent']), 'rec', f(mm['detection_recall_percent']),
                  'cMAE', f(mm['conditional_MAE_deg']), 'cAcc', f(mm['conditional_Acc10_percent']),
                  'oAcc', f(mm['overall_Acc10_percent']), 'clip', mm['clipped_samples'], 'n', mm['speech_frames'], mm['nonspeech_frames'])
    for v in sv:
        mm = syn['all'][v]
        print('synthetic-holdout', v, json.dumps({k: mm[k] for k in ('no_source_rate_speech_percent', 'false_alarm_rate_nonspeech_percent',
              'detection_precision_percent', 'detection_recall_percent', 'conditional_MAE_deg', 'conditional_Acc10_percent',
              'overall_Acc10_percent', 'clipped_samples')}))
    print(json.dumps(verdicts, indent=1))


def cmd_record(args):
    load = lambda p: json.loads((OUT / p).read_text()) if (OUT / p).exists() else None
    conclusions = json.loads(Path(args.conclusions).read_text()) if args.conclusions else None
    outputs = {pv.rel(p): tb.sha256(p) for p in sorted(OUT.rglob('*')) if p.is_file() and HOLD_DIR not in p.parents}
    doc = dict(title='PhaseCoder research preprocessing (PHASE 5 items 2-3): official input scale, causal common gain, holdout',
               date='2026-11-30', registration=dict(file='PROTOCOL.md', block='Registered 2026-11-30 23:03 KST: PHASE 5',
                                                    items=[2, 3], commit='8fa6ca4f8'),
               status='Separate research condition (never the paper reproduction or Track B); the official encoder unmodified',
               runner=dict(file='recipes/phasecoder_research_20261130.py', sha256=runner_sha()),
               scenes_helper=dict(file='recipes/phasecoder_research_scenes.py', sha256=tb.sha256(PKG / 'recipes/phasecoder_research_scenes.py')),
               scale_search=load('scale-search.json'), inventory=load('inventory.json'), config=load('config.json'),
               cap_selection=load('cap-selection.json'),
               frozen_design=load('frozen-design.json'), fetched=load('fetched.json'), holdout=load('holdout.json'),
               conclusions=conclusions, outputs_sha256=outputs,
               holdout_data_files=load('fetched.json')['files'] if load('fetched.json') else None,
               commands=[load(p.name) for p in sorted(OUT.glob('command-*.json'))])
    pv.write_json(EVIDENCE, doc)
    print(EVIDENCE, tb.sha256(EVIDENCE))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subcommand', choices=('scale-search', 'inventory', 'config', 'select-cap', 'freeze', 'fetch', 'holdout',
                                           'record'))
    ap.add_argument('--holdout-settings')
    ap.add_argument('--conclusions')
    args = ap.parse_args()
    ensure_env()
    OUT.mkdir(parents=True, exist_ok=True)
    dict(**{'scale-search': cmd_scale_search, 'select-cap': cmd_select_cap}, inventory=cmd_inventory, config=cmd_config,
         freeze=cmd_freeze,
         fetch=cmd_fetch, holdout=cmd_holdout, record=cmd_record)[args.subcommand](args)


if __name__ == '__main__':
    main()
