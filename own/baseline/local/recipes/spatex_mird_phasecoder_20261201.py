"""PhaseCoder secondary on MIRD (characteristic only; approval unchanged). Helper of recipes/spatex_mird_20261201.py,
PROTOCOL.md "Registered 2026-12-01 00:38 KST: SPATEX on measured real room impulse responses (MIRD)" (commit 85daff05a).

The frozen PhaseCoder research condition is used unchanged: recipes/phasecoder_research_20261130.py (imported read-only:
synth_run -> run_variants -> causal_gain_db, summarize -> phasecoder_validity frame_metrics = the official 38-way decoding on
the signed grid) with G_max from .artifacts/outputs/phasecoder-research-20261130/frozen-design.json.

  settings  [env/spatex]     stream settings (seed, speakers, utterances, positions, pauses), written before generation
  streams   [env/spatex]     single-talker streams from the MIRD RIRs (48 -> 16 kHz), LibriSpeech test-clean, no noise,
                             native level (no scaling); the timeline/mask rules of recipes/phasecoder_research_scenes.py
  run       [env/phasecoder, CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu, taskset 2 cores]
            variants: research condition 'agc' (frozen causal common gain) and 'plain33' (no gain) at native level and
            +-10 dB; azimuth error folded for the linear-array front/back mirror (truth phi or -phi, whichever is closer
            to the decoded direction), then the frozen summarize()
Outputs: .artifacts/outputs/spatex-mird-20261201/phasecoder/.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
ART = (PKG / '.artifacts').resolve()
OUT = ART / 'outputs/spatex-mird-20261201/phasecoder'
STREAMS = OUT / 'streams'
LIBRI = ART / 'data/libri-verified/LibriSpeech/test-clean'
FROZEN = ART / 'outputs/phasecoder-research-20261130/frozen-design.json'
FS = 16000
SEED = 20261202
OFFSETS = (-10, 0, 10)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, default=float) + '\n')


def base():
    sys.path.insert(0, str(PKG / 'recipes'))
    import spatex_mird_20261201 as sm                       # noqa: E402  same MAT inventory and convention
    return sm


def phi_deg(mird_angle, sign):
    """PhaseCoder label: atan2(y, x) about the centroid in the array frame of spatex_mird (array on x, broadside +y)."""
    a = math.radians(sign * mird_angle)                      # SPATEX azimuth (from +y toward +x)
    return math.degrees(math.atan2(math.cos(a), math.sin(a)))


def cmd_settings(args):
    import numpy as np
    import soundfile as sf
    sm = base()
    assert not (OUT / 'settings.json').exists(), 'written once'
    conv = json.loads((sm.OUT / 'convention.json').read_text())
    rng = np.random.default_rng(SEED)
    spk = sorted(p.name for p in LIBRI.iterdir() if p.is_dir())
    speakers = sorted(rng.choice(spk, size=8, replace=False).tolist())
    lib = []
    for s in speakers:
        for f in sorted((LIBRI / s).rglob('*.flac')):
            if sf.info(str(f)).frames >= 2.0 * FS:
                lib.append(str(f.relative_to(LIBRI)))
    angles = list(range(-90, 91, 15))
    streams = []
    for rt in sm.RTS:
        for d in sm.DISTANCES:
            for j in range(13):                                   # each angle 3 times per RT60 x distance
                pos = [angles[j], angles[(j + 4) % 13], angles[(j + 8) % 13]]
                picks = rng.choice(len(lib), size=3, replace=False).tolist()
                pauses = rng.uniform(0.5, 3.0, size=2).tolist()
                streams.append(dict(index=len(streams), rt=rt, distance_m=d, mird_angles_deg=pos,
                                    phi_deg=[phi_deg(a, conv['mapping']['sign']) for a in pos],
                                    utterances=[lib[i] for i in picks], pauses_s=pauses))
    doc = dict(written=now(), seed=SEED, speakers=speakers, library_files=len(lib), lead_s=1.5, tail_s=1.0, max_utt_s=4.0,
               mask_db=30.0, noise='none', level='native (LibriSpeech x measured RIR, no scaling)',
               rir_resampling='torchaudio Resample(48000, 16000)', convention_sign=conv['mapping']['sign'],
               mic_xyz_m=sm.mic_xyz().tolist(), streams=streams,
               rules='timeline lead, utt1, pause1, utt2, pause2, utt3, tail; speech mask = 10 ms blocks of the dry '
                     'utterance with RMS >= 95th-percentile block RMS - 30 dB (recipes/phasecoder_research_scenes.py)')
    write_json(OUT / 'settings.json', doc)
    print(len(streams), 'streams;', len(lib), 'utterances from', speakers)


def cmd_streams(args):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from scipy.signal import fftconvolve
    torch.set_num_threads(2)
    sm = base()
    s = json.loads((OUT / 'settings.json').read_text())
    STREAMS.mkdir(parents=True, exist_ok=False)
    rs = torchaudio.transforms.Resample(sm.FS_RIR, FS)
    mats = sm.mat_files()
    cache = {}
    meta = dict(settings_sha256=sha256_file(OUT / 'settings.json'), generator_sha256=sha256_file(Path(__file__)), streams=[])
    for st in s['streams']:
        segs, total = [], int(s['lead_s'] * FS)
        for u, (ang, utt) in enumerate(zip(st['mird_angles_deg'], st['utterances'])):
            key = (st['rt'], st['distance_m'], ang)
            if key not in cache:
                rir, _ = sm.load_rir(mats[key])
                cache[key] = rs(torch.from_numpy(rir.astype(np.float32))).numpy().astype(np.float64)
            x, sr = sf.read(str(LIBRI / utt), dtype='float64')
            assert sr == FS
            x = x[:int(s['max_utt_s'] * FS)]
            y = np.stack([fftconvolve(x, h)[:len(x)] for h in cache[key]], axis=1)
            blk = x[:len(x) // 160 * 160].reshape(-1, 160)
            brms = 20 * np.log10(np.sqrt(np.mean(blk ** 2, axis=1)) + 1e-12)
            act = np.repeat(brms >= np.percentile(brms, 95) - s['mask_db'], 160)
            act = np.concatenate([act, np.zeros(len(x) - len(act), bool)])
            segs.append(dict(start=total, y=y, act=act))
            total += len(x) + (int(st['pauses_s'][u] * FS) if u < 2 else 0)
        total += int(s['tail_s'] * FS)
        sig = np.zeros((total, 8))
        mask = np.zeros(total, np.uint8)
        seg_id = -np.ones(total, np.int8)
        for u, g in enumerate(segs):
            sig[g['start']:g['start'] + len(g['y'])] += g['y']
            mask[g['start']:g['start'] + len(g['act'])] = g['act']
            seg_id[g['start']:g['start'] + len(g['y'])] = u
        name = f"stream{st['index']:03d}.npz"
        level = float(10 * np.log10(np.mean(sig[mask == 1] ** 2)))
        np.savez(STREAMS / name, audio=sig.astype(np.float32), mask=mask, segment=seg_id,
                 azimuth_deg=np.array(st['phi_deg']), mic_coordinates_m=np.array(s['mic_xyz_m']))
        meta['streams'].append(dict(file=name, sha256=sha256_file(STREAMS / name), geometry='mird_linear_8x8cm',
                                    level_dbfs=round(level, 2), snr_db=None, mics=8, rt60_s=float(st['rt']),
                                    distance_m=st['distance_m'], mird_angles_deg=st['mird_angles_deg'],
                                    samples=int(total), peak=float(np.abs(sig).max())))
    write_json(STREAMS / 'streams.json', meta)
    lv = [m['level_dbfs'] for m in meta['streams']]
    print(len(meta['streams']), 'streams; native speech level dBFS min/median/max', min(lv), float(np.median(lv)), max(lv))


def fold(post, truth, active):
    """Linear-array mirror: replace each truth phi by -phi when -phi is closer to the decoded 37-way direction."""
    import numpy as np
    import phasecoder_validity_20261130 as pv
    deg = pv.GRIDS['signed'](post[:, :pv.NO_SOURCE].argmax(axis=1))[:, None]
    e1, e2 = pv.circ(deg, truth), pv.circ(deg, -truth)
    return np.where(active & (e2 < e1), -truth, truth)


def latency(pr, pv, m, rows, gmax, n_frames=40):
    """Per-frame processing time of the frozen condition, frame by frame (batch 1, as in streaming): the causal gain of
    frame k from the frames before it (frozen causal_gain_db on the last M_frames + 1 powers, identical to the full-history
    value) plus one official inference (features + eval_step). The first call (JIT compile) is excluded."""
    import time
    import numpy as np
    with np.load(STREAMS / rows[0]['info']['recording']) as z:
        audio, coords = z['audio'], z['mic_coordinates_m']
    n = min(len(audio) // pr.FRAME, n_frames + 1)
    P = pr.frame_powers(audio, n)
    emb = m.embeddings(coords)
    frames = audio[:n * pr.FRAME].reshape(n, pr.FRAME, -1).astype(np.float32)
    m.run(frames[:1], emb, batch=1)                                   # warm-up / JIT
    tg, ti = [], []
    M = pr.DESIGN['M_frames']
    for k in range(1, n):
        t0 = time.perf_counter()
        g = pr.causal_gain_db(P[max(0, k - M):k + 1], gmax)[-1]
        t1 = time.perf_counter()
        m.run((frames[k:k + 1] * np.float32(10 ** (g / 20))).astype(np.float32), emb, batch=1)
        t2 = time.perf_counter()
        tg.append(t1 - t0)
        ti.append(t2 - t1)
    q = lambda v: dict(median_ms=1e3 * float(np.median(v)), p90_ms=1e3 * float(np.percentile(v, 90)),
                       max_ms=1e3 * float(np.max(v)))
    tot = np.array(tg) + np.array(ti)
    return dict(frames=len(tg), frame_ms=1e3 * pr.FRAME / FS, gain=q(tg), inference=q(ti), total=q(tot),
                real_time_factor_median=float(np.median(tot)) / (pr.FRAME / FS),
                note='CPU, 2 cores (taskset), JAX_PLATFORMS=cpu; algorithmic latency = one 250 ms frame plus this time')


def cmd_run(args):
    import numpy as np
    sys.path.insert(0, str(PKG / 'recipes'))
    import phasecoder_research_20261130 as pr                  # noqa: E402  frozen research condition, read-only
    import phasecoder_validity_20261130 as pv                  # noqa: E402
    pv.ensure_env()
    frozen = json.loads(FROZEN.read_text())
    gmax = frozen['design']['G_max_db']
    assert {k: v for k, v in frozen['design'].items() if k != 'G_max_db'} == \
        {k: v for k, v in pr.DESIGN.items() if k != 'cap_candidates_db'}, 'runner design differs from the frozen design'
    variants = {}
    for off in OFFSETS:
        tag = 'native' if off == 0 else f'{off:+d}dB'
        variants[f'agc_{tag}'] = (off, gmax)
        variants[f'plain33_{tag}'] = (off, None)
    m = pv.Model()
    meta, rows = pr.synth_run(m, STREAMS, variants)
    m.check_checkpoint_unchanged()
    names = list(variants)
    for r in rows:
        for v in names:
            r['arrays'][f'truthf__{v}'] = fold(r['arrays'][f'post__{v}'], r['arrays']['truth'], r['arrays']['active'])

    def pooled(sel, v):
        cat = lambda k: np.concatenate([r['arrays'][k] for r in sel])
        return pr.summarize(cat(f'post__{v}'), cat(f'truthf__{v}'), cat('active'), cat('nonspeech'), cat('keep'),
                            cat(f'gain__{v}'), cat(f'peak__{v}'), sum(r['clipped'][v] for r in sel), cat(f'inlv__{v}'),
                            cat(f'outlv__{v}'))

    def unfolded(sel, v):
        cat = lambda k: np.concatenate([r['arrays'][k] for r in sel])
        return {k: pv.frame_metrics(cat(f'post__{v}'), cat('truth'), cat('active'), cat('nonspeech'), grid='signed')[k]
                for k in ('conditional_MAE_deg', 'conditional_Acc10_percent', 'overall_Acc10_percent')}

    info = {r['info']['recording']: r['info'] for r in rows}
    st = {x['file']: x for x in meta['streams']}
    res = dict(written=now(), frozen_design=dict(file=str(FROZEN.relative_to(ART)), sha256=sha256_file(FROZEN),
                                                 G_max_db=gmax),
               research_runner_sha256=sha256_file(PKG / 'recipes/phasecoder_research_20261130.py'),
               variants={k: dict(offset_db=o, cap_db=c) for k, (o, c) in variants.items()},
               folding='truth phi -> -phi when closer to the decoded direction (linear array on x: mirror y -> -y)',
               all={v: pooled(rows, v) for v in names},
               all_unfolded_diagnostic={v: unfolded(rows, v) for v in names}, cells={})
    for rt in sorted({x['rt60_s'] for x in st.values()}):
        for d in sorted({x['distance_m'] for x in st.values()}):
            sel = [r for r in rows if st[r['info']['recording']]['rt60_s'] == rt and st[r['info']['recording']]['distance_m'] == d]
            res['cells'][f'RT60 {rt:.2f} s / {d} m'] = {v: pooled(sel, v) for v in names}
    # coordinator addition (2026-12-01): input level and gain on non-speech frames (noise-floor change)
    for v in names:
        sel_in = np.concatenate([r['arrays'][f'inlv__{v}'][r['arrays']['nonspeech']] for r in rows])
        sel_out = np.concatenate([r['arrays'][f'outlv__{v}'][r['arrays']['nonspeech']] for r in rows])
        real = sel_in > -250                                   # frames that are not digital silence
        q = lambda x: dict(n=int(len(x)), median=float(np.median(x)), p10=float(np.percentile(x, 10)),
                           p90=float(np.percentile(x, 90))) if len(x) else None
        res['all'][v]['nonspeech_frames_digital_silence'] = int((~real).sum())
        res['all'][v]['nonspeech_level_in_dbfs_non_silent'] = q(sel_in[real])
        res['all'][v]['nonspeech_level_change_db_non_silent'] = q(sel_out[real] - sel_in[real])
    res['latency'] = latency(pr, pv, m, rows, gmax)
    write_json(OUT / 'results.json', res)
    keys = ('speech_frames', 'detection_recall_percent', 'detection_precision_percent', 'conditional_MAE_deg',
            'conditional_Acc10_percent', 'overall_Acc10_percent', 'false_alarm_rate_nonspeech_percent', 'clipped_samples')
    for v in names:
        print(v, {k: (round(res['all'][v][k], 2) if isinstance(res['all'][v][k], float) else res['all'][v][k]) for k in keys})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    for n in ('settings', 'streams', 'run'):
        sp.add_parser(n)
    args = ap.parse_args()
    {'settings': cmd_settings, 'streams': cmd_streams, 'run': cmd_run}[args.cmd](args)


if __name__ == '__main__':
    main()
