"""SPATEX on measured real room impulse responses (MIRD), PROTOCOL.md block
"Registered 2026-12-01 00:38 KST: SPATEX on measured real room impulse responses (MIRD), before any download or run"
(commit 85daff05a).

Steps (each writes a timestamped JSON under .artifacts/outputs/spatex-mird-20261201/):
  archives    SHA-256 / size of the three uniform 8 cm MIRD archives (fetched read-only with curl --interface wlp9s0 into
              .artifacts/data/mird/), extraction into the same folder, MAT inventory              [env/spatex]
  convention  direct-path delays of every RIR: sign of the MIRD angle versus microphone index; mapping to the SPATEX frame
              (array on the x-axis, broadside +y, azimuth from +y toward +x); written before any SPATEX run
  settings    scene settings (seed, speakers, utterances, crops, positions, SIRs), written before generation
  generate    240 scenes in the official saved-testset layout (mixture/target PCM16 WAV + meta JSON); mixing exactly as
              LibriSpeechTSEDataset._spatialize_reverb (official spatialize_source with a RIR, interferer scaled to the
              all-microphone mean power of the target image times 10^(-SIR/10)), RIRs resampled 48 -> 8 kHz
  run         official pact.inference.extract (released spatex_variable, unmodified), CPU, 2 threads, nice 10
  score       official metric code: network_TACDeFTAN2.metrics (dILD / dIPD / dITD, channel-averaged SI-SNR) and
              external_baseline_common.reference_channel_paper_metrics (reference SI-SNRi, SNRi, PESQ, STOI);
              criterion per the registration, reported per RT60 x distance
  record      evidence/inputs/spatex-mird-20261201.json
Run: cwd = .artifacts/src/spatex, .artifacts/env/spatex/bin/python -B <this file> <step>.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zipfile

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
ART = (PKG / '.artifacts').resolve()
TREE = ART / 'src/spatex'
DATA = ART / 'data/mird'
OUT = ART / 'outputs/spatex-mird-20261201'
SCENES = OUT / 'scenes'
EVIDENCE = PKG / 'evidence/inputs/spatex-mird-20261201.json'
LIBRI = ART / 'data/libri-verified/LibriSpeech'
URL = ('https://www.iks.rwth-aachen.de/fileadmin/user_upload/downloads/forschung/tools-downloads/'
       'Impulse_response_Acoustic_Lab_Bar-Ilan_University__Reverberation_{rt}s__8-8-8-8-8-8-8.zip')
RTS = ('0.160', '0.360', '0.610')
DISTANCES = (1, 2)
SPACING = 0.08
N_MICS = 8
SR = 8000
FS_RIR = 48000
C = 343.0
SEED = 20261201
PER_CELL = 40
SEGMENT = 2.0
MIN_GAP = 15.0


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=1, default=float) + '\n')
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def mem_guard():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:') and int(line.split()[1]) / 2 ** 20 < 20:
            raise SystemExit('MemAvailable below 20 GiB: stopping')


def setup(threads=2):
    assert Path.cwd().resolve() == TREE, f'run with cwd = {TREE}'
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    import torch
    torch.set_num_threads(threads)
    return torch


# ----------------------------------------------------------------------------------------------------- data
def archive_name(rt):
    return URL.format(rt=rt).rsplit('/', 1)[1]


MAT_RE = re.compile(r'_(\d)m_(\d{3})\.mat$')


def mat_files():
    """{(rt, distance_m, mird_angle_deg): path} from the extracted archives."""
    out = {}
    for rt in RTS:
        for p in sorted(DATA.rglob('*.mat')):
            if f'{rt}s' not in str(p.relative_to(DATA)):
                continue
            m = MAT_RE.search(p.name)
            if not m:
                continue
            code = int(m.group(2))
            ang = code if code <= 90 else code - 360
            out[(rt, int(m.group(1)), ang)] = p
    return out


def load_rir(path):
    """MIRD MAT -> float64 array [8, L] at 48 kHz (the 2-D numeric variable with 8 channels)."""
    import numpy as np
    from scipy.io import loadmat
    d = loadmat(str(path))
    arrs = [(k, v) for k, v in d.items() if not k.startswith('__') and isinstance(v, np.ndarray) and v.ndim == 2
            and N_MICS in v.shape and v.dtype.kind == 'f']
    assert len(arrs) == 1, [(k, getattr(v, 'shape', None)) for k, v in d.items()]
    k, v = arrs[0]
    v = v.astype(np.float64)
    return (v.T if v.shape[1] == N_MICS else v), k


def cmd_archives(args):
    rows = []
    for rt in RTS:
        p = DATA / archive_name(rt)
        assert p.exists(), p
        rows.append(dict(file=p.name, url=URL.format(rt=rt), bytes=p.stat().st_size, sha256=sha256_file(p)))
        with zipfile.ZipFile(p) as z:
            infos = z.infolist()
            for i in infos:
                dest = (DATA / i.filename).resolve()
                assert str(dest).startswith(str(DATA.resolve()) + os.sep), i.filename
            todo = [i for i in infos if not (DATA / i.filename).exists()]
            z.extractall(DATA, members=todo)
            rows[-1]['members'] = len(infos)
            rows[-1]['members_bytes'] = sum(i.file_size for i in infos)
            rows[-1]['member_names'] = [i.filename for i in infos]
    mats = mat_files()
    rir, key = load_rir(next(iter(mats.values())))
    doc = dict(written=now(), archives=rows, mat_files=len(mats),
               keys=sorted(f'{rt}s/{d}m/{a}' for rt, d, a in mats), rir_variable=key, rir_shape_ch_samples=list(rir.shape),
               rir_assumed_rate_hz=FS_RIR)
    write_json(OUT / 'archives.json', doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ('keys',)}, indent=1, default=str)[:3000])
    print(len(mats), 'MAT files')


# ----------------------------------------------------------------------------------------------------- convention
def direct_delays(rir):
    """Direct-path arrival per channel (samples at 48 kHz): first peak >= 50 % of the channel's maximum |h|, refined by a
    parabolic fit; plus the delays of channels 2..8 relative to channel 1 from the cross-correlation of the first 2 ms
    around the direct path."""
    import numpy as np
    out = []
    for h in rir:
        a = np.abs(h)
        k = int(np.flatnonzero(a >= 0.5 * a.max())[0])
        k = k + int(np.argmax(a[k:k + 24]))
        if 0 < k < len(a) - 1:
            l, c, r = a[k - 1], a[k], a[k + 1]
            off = 0.5 * (l - r) / (l - 2 * c + r) if (l - 2 * c + r) != 0 else 0.0
        else:
            off = 0.0
        out.append(k + off)
    return np.array(out)


def cmd_convention(args):
    import numpy as np
    mats = mat_files()
    rows = []
    from scipy.io import loadmat
    meta_checks = []
    for (rt, d, ang), p in sorted(mats.items()):
        rir, _ = load_rir(p)
        mp = loadmat(str(p))['metapar'][0, 0]
        sp = loadmat(str(p))['simpar'][0, 0]
        meta_checks.append(dict(key=f'{rt}/{d}/{ang}', azimuth=int(np.squeeze(mp['azimuth'])),
                                distance=int(np.squeeze(mp['distance'])), mic_position=str(np.squeeze(mp['mic_position'])),
                                fs=int(np.squeeze(sp['fs'])), reverberation=float(np.squeeze(mp['reverberation']))))
        assert meta_checks[-1]['azimuth'] % 360 == ang % 360 and meta_checks[-1]['distance'] == d, meta_checks[-1]
        assert meta_checks[-1]['fs'] == FS_RIR and abs(meta_checks[-1]['reverberation'] - float(rt)) < 1e-6
        t = direct_delays(rir) / FS_RIR                               # seconds
        idx = np.arange(N_MICS)
        slope = float(np.polyfit(idx, t, 1)[0])                       # s per microphone index
        # far-field model with microphone m at x_m = (m - 3.5) * 0.08 and the source in direction (sin a, cos a):
        # t_m = const - x_m sin(a) / c  ->  slope = -0.08 sin(a) / c
        pred_pos = -SPACING * math.sin(math.radians(ang)) / C          # if a = +angle
        rows.append(dict(rt=rt, distance_m=d, mird_angle_deg=ang, slope_us_per_mic=slope * 1e6,
                         farfield_slope_if_a_equals_angle_us=pred_pos * 1e6,
                         direct_path_ms=(t * 1e3).round(4).tolist()))
    pos = [r for r in rows if r['mird_angle_deg'] > 0]
    agree = sum(np.sign(r['slope_us_per_mic']) == np.sign(r['farfield_slope_if_a_equals_angle_us']) for r in pos)
    sign = 1 if agree > len(pos) / 2 else -1
    fit = np.array([[r['slope_us_per_mic'], sign * r['farfield_slope_if_a_equals_angle_us']] for r in rows])
    doc = dict(
        written=now(),
        method='direct-path arrival per channel (first |h| peak >= 50 % of the channel maximum, parabolic refinement, '
               '48 kHz); linear fit of arrival time versus microphone index; compared with the far-field slope '
               '-0.08 sin(a) / c for microphone m at x = (m - 3.5) * 0.08 m (m = 0..7 = MIRD channels 1..8)',
        positive_angles_checked=len(pos), positive_angles_agreeing_with_a_equals_angle=int(agree),
        mapping=dict(mic_x_m=[round((m - 3.5) * SPACING, 3) for m in range(N_MICS)], mic_y_m=0.0, mic_z_m=0.0,
                     spatex_azimuth_deg=('MIRD angle' if sign == 1 else '-(MIRD angle)') + ' mod 360 (from +y toward +x)',
                     sign=sign),
        mat_metadata=dict(all_filenames_match_metapar_azimuth_distance=True, fs_hz=FS_RIR,
                          mic_position_field=sorted({m['mic_position'] for m in meta_checks}),
                          mic_factors_note='metapar.mic_factors (per-microphone factors) are NOT applied: RIRs used as '
                                           'provided; the reference is the target image through the same RIRs'),
        slope_correlation=float(np.corrcoef(fit[:, 0], fit[:, 1])[0, 1]),
        slope_ratio_median=float(np.median(fit[np.abs(fit[:, 1]) > 1e-9, 0] / fit[np.abs(fit[:, 1]) > 1e-9, 1])),
        rows=rows)
    write_json(OUT / 'convention.json', doc)
    print(json.dumps({k: v for k, v in doc.items() if k != 'rows'}, indent=1))
    for r in rows:
        if r['rt'] == '0.360':
            print(r['distance_m'], r['mird_angle_deg'], round(r['slope_us_per_mic'], 2),
                  round(sign * r['farfield_slope_if_a_equals_angle_us'], 2))


def spatex_azimuth(ang):
    sign = json.loads((OUT / 'convention.json').read_text())['mapping']['sign']
    return float((sign * ang) % 360)


def mic_xyz():
    import numpy as np
    return np.array([[(m - 3.5) * SPACING, 0.0, 0.0] for m in range(N_MICS)])


# ----------------------------------------------------------------------------------------------------- scenes
def cmd_settings(args):
    """All random draws, written before any audio is generated."""
    import random
    import numpy as np
    import soundfile as sf
    torch = setup(2)
    import torchaudio
    from src.training.dataset import _scan_librispeech
    assert (OUT / 'convention.json').exists()
    assert not (OUT / 'scene-settings.json').exists(), 'settings are written once'
    spk_utts = _scan_librispeech(str(LIBRI), ['test-clean'])
    speakers = sorted(spk_utts)
    rng = random.Random(SEED)
    angles = list(range(-90, 91, 15))
    T = int(SEGMENT * SR)
    rs = torchaudio.transforms.Resample(16000, SR)
    scenes = []
    for rt in RTS:
        for d in DISTANCES:
            for i in range(PER_CELL):
                tgt = rng.choice(speakers)
                ints = rng.sample([s for s in speakers if s != tgt], 2)
                utts = [rng.choice(spk_utts[tgt])] + [rng.choice(spk_utts[s]) for s in ints]
                crops = []
                for u in utts:                                         # as dataset._load_wav: resample, then crop
                    wav, sr = torchaudio.load(u)
                    n8 = rs(wav.mean(0, keepdim=True)).shape[1]
                    crops.append(rng.randint(0, n8 - T) if n8 > T else 0)
                pos = rng.sample(angles, 3)                             # distinct MIRD positions: >= 15 deg apart
                sirs = [rng.uniform(-5, 5) for _ in range(2)]
                scenes.append(dict(id=f'{len(scenes):03d}', rt=rt, distance_m=d, target_speaker=tgt,
                                   interferer_speakers=ints,
                                   utterances=[str(Path(u).relative_to(LIBRI)) for u in utts], crops_8k=crops,
                                   mird_angles_deg=pos, spatex_azimuths_deg=[spatex_azimuth(a) for a in pos],
                                   sir_db=sirs))
    gaps = [min(abs(a - b) for a in s['mird_angles_deg'] for b in s['mird_angles_deg'] if a != b) for s in scenes]
    assert min(gaps) >= MIN_GAP
    doc = dict(written=now(), seed=SEED, rng='random.Random(seed), draws in scene order', librispeech='test-clean (local '
               'verified copy, speakers with >= 2 utterances, dataset._scan_librispeech)', per_cell=PER_CELL,
               segment_s=SEGMENT, sample_rate=SR, rir_resampling='torchaudio Resample(48000, 8000) on every RIR channel',
               mixing='LibriSpeechTSEDataset._spatialize_reverb: target image = spatialize_source(target, rir); each '
                      'interferer image scaled by sqrt(P_target / P_interferer) * 10^(-SIR/20), P = mean square over all '
                      'microphones and samples; SIR uniform -5..5 dB per interferer; no noise',
               writing='build_testsets._save_audio_int16 (PCM16, clamp to [-1, 1]); a scene whose float mixture peak is '
                       '>= 1 is scaled jointly (mixture and target image) by 0.99 / peak before writing, recorded per scene '
                       '(measured RIRs have no absolute scale; a joint scale changes no scale-invariant metric)',
               mic_xyz_m=mic_xyz().tolist(), min_angle_gap_deg=MIN_GAP, min_gap_drawn=min(gaps), scenes=scenes)
    write_json(OUT / 'scene-settings.json', doc)
    print(len(scenes), 'scenes; min gap', min(gaps))


def resampled_rirs(torch):
    import numpy as np
    import torchaudio
    rs = torchaudio.transforms.Resample(FS_RIR, SR)
    cache = {}
    for key, p in mat_files().items():
        rir, _ = load_rir(p)
        cache[key] = rs(torch.from_numpy(rir.astype(np.float32)))
    return cache


def cmd_generate(args):
    import numpy as np
    torch = setup(2)
    import torchaudio
    from src.training.dataset import spatialize_source
    from src.training.build_testsets import _save_audio_int16
    st = json.loads((OUT / 'scene-settings.json').read_text())
    rirs = resampled_rirs(torch)
    rs = torchaudio.transforms.Resample(16000, SR)
    T = int(SEGMENT * SR)
    xyz = mic_xyz()
    rows = []
    for s in st['scenes']:
        mem_guard()
        wavs = []
        for u, c in zip(s['utterances'], s['crops_8k']):
            wav, sr = torchaudio.load(str(LIBRI / u))
            assert sr == 16000
            w = rs(wav.mean(0, keepdim=True)).squeeze(0)
            w = w[c:c + T] if w.shape[0] > T else torch.nn.functional.pad(w, (0, T - w.shape[0]))
            wavs.append(w)
        keys = [(s['rt'], s['distance_m'], a) for a in s['mird_angles_deg']]
        target = spatialize_source(wavs[0], s['spatex_azimuths_deg'][0], N_MICS, SPACING, SR, rir=rirs[keys[0]])
        mixture = target.clone()
        for i in (1, 2):
            imc = spatialize_source(wavs[i], s['spatex_azimuths_deg'][i], N_MICS, SPACING, SR, rir=rirs[keys[i]])
            tp = (target ** 2).mean().clamp(min=1e-10)
            ip = (imc ** 2).mean().clamp(min=1e-10)
            mixture = mixture + imc * torch.sqrt(tp / ip) * (10 ** (-s['sir_db'][i - 1] / 20))
        peak = float(mixture.abs().max())
        scale = 0.99 / peak if peak >= 1.0 else 1.0
        mixture, target = mixture * scale, target * scale
        for sub in ('mixture', 'target', 'meta'):
            (SCENES / sub).mkdir(parents=True, exist_ok=True)
        _save_audio_int16(SCENES / 'mixture' / f"{s['id']}.wav", mixture, SR)
        _save_audio_int16(SCENES / 'target' / f"{s['id']}.wav", target, SR)
        meta = dict(n_valid_mics=N_MICS, geometry_type='linear (MIRD measured)', azim_deg=s['spatex_azimuths_deg'][0],
                    source_azimuths_deg=s['spatex_azimuths_deg'], mird_angles_deg=s['mird_angles_deg'],
                    mic_xyz=xyz.tolist(), rt60_s=float(s['rt']), distance_m=s['distance_m'], sir_db=s['sir_db'],
                    float_peak=peak, joint_scale=scale)
        (SCENES / 'meta' / f"{s['id']}.json").write_text(json.dumps(meta) + '\n')
        rows.append(dict(id=s['id'], float_peak=peak, joint_scale=scale,
                         target_level_dbfs=float(10 * torch.log10((target ** 2).mean())),
                         mixture_level_dbfs=float(10 * torch.log10((mixture ** 2).mean()))))
    files = {str(p.relative_to(SCENES)): sha256_file(p) for p in sorted(SCENES.rglob('*')) if p.is_file()}
    write_json(OUT / 'scenes.json', dict(written=now(), rows=rows, files=files,
                                        scaled_scenes=[r['id'] for r in rows if r['joint_scale'] != 1.0]))
    print(len(rows), 'scenes;', sum(r['joint_scale'] != 1.0 for r in rows), 'jointly scaled;',
          'mixture level dBFS', np.percentile([r['mixture_level_dbfs'] for r in rows], [0, 50, 100]))


# ----------------------------------------------------------------------------------------------------- run / score
def load_scene(torch, sid):
    import torchaudio
    mix, sr = torchaudio.load(str(SCENES / 'mixture' / f'{sid}.wav'))       # as SavedTSETestset._load_audio
    tgt, _ = torchaudio.load(str(SCENES / 'target' / f'{sid}.wav'))
    meta = json.loads((SCENES / 'meta' / f'{sid}.json').read_text())
    assert sr == SR and mix.shape == tgt.shape == (N_MICS, int(SEGMENT * SR))
    return mix, tgt, meta


def cmd_run(args):
    import soundfile as sf
    torch = setup(2)
    from pact.inference import load_model, extract
    assert sha256_file(TREE / 'checkpoints/spatex_variable.pt') == \
        '99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815'
    model = load_model(str(TREE / 'configs/spatex_variable.json'), str(TREE / 'checkpoints/spatex_variable.pt'), 'cpu')
    st = json.loads((OUT / 'scene-settings.json').read_text())
    (OUT / 'outputs').mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    times = {}
    for s in st['scenes']:
        out = OUT / 'outputs' / f"{s['id']}.wav"
        if out.exists():
            continue
        mem_guard()
        mix, tgt, meta = load_scene(torch, s['id'])
        t0 = time.perf_counter()
        y = extract(model, mix[None], torch.tensor(meta['mic_xyz'], dtype=torch.float32)[None], meta['azim_deg'])[0]
        times[s['id']] = time.perf_counter() - t0
        sf.write(str(out), y.numpy().T, SR, subtype='FLOAT')
        if int(s['id']) % 20 == 0:
            print(s['id'], round(times[s['id']], 2), flush=True)
    write_json(OUT / 'run.json', dict(written=now(), seconds_total=time.time() - t_all, seconds_per_scene=times,
                                      torch=torch.__version__, threads=torch.get_num_threads(),
                                      interface='pact.inference.extract(model, mixture[1,8,16000], mic_xyz[1,8,3], '
                                                'azim_deg) on the PCM16 scene loaded with torchaudio'))


def cmd_score(args):
    import numpy as np
    import soundfile as sf
    torch = setup(2)
    from src.training.network_TACDeFTAN2 import metrics
    from src.training.external_baseline_common import reference_channel_paper_metrics
    st = json.loads((OUT / 'scene-settings.json').read_text())
    rows = []
    for s in st['scenes']:
        mix, tgt, meta = load_scene(torch, s['id'])
        y, sr = sf.read(str(OUT / 'outputs' / f"{s['id']}.wav"), dtype='float32', always_2d=True)
        y = torch.from_numpy(y.T.copy())
        m = metrics(mix[None], y[None], tgt[None])
        r = reference_channel_paper_metrics(mix[None], y[None], tgt[None], sample_rate=SR)
        a = np.asarray(y)
        rows.append(dict(id=s['id'], rt=s['rt'], distance_m=s['distance_m'], mird_angles_deg=s['mird_angles_deg'],
                         sir_db=s['sir_db'], **{k: float(v[0]) for k, v in m.items()},
                         **{k: float(v[0]) for k, v in r.items()},
                         nan=int(np.isnan(a).sum()), inf=int(np.isinf(a).sum()),
                         clipped_abs_ge_1=int((np.abs(a) >= 1).sum()), output_peak=float(np.abs(a).max())))
    key = 'reference_scale_invariant_signal_noise_ratio_i'
    def group(sel):
        v = np.array([r[key] for r in sel])
        g = lambda k: float(np.mean([r[k] for r in sel]))
        return dict(scenes=len(sel), mean_reference_si_snri_db=float(v.mean()), median_reference_si_snri_db=float(np.median(v)),
                    wrong_talker_rate=float((v < 0).mean()), mean_reference_snri_db=g('reference_signal_noise_ratio_i'),
                    mean_si_snri_channel_avg_db=g('scale_invariant_signal_noise_ratio_i'),
                    dILD_dB=g('delta_ILD_mean'), dIPD_rad=g('delta_IPD_mean'), dITD_us=g('delta_ITD_gccphat_mean'),
                    pesq_nb=g('pesq_nb'), stoi=g('stoi'))
    cells = {f'RT60 {rt} s / {d} m': group([r for r in rows if r['rt'] == rt and r['distance_m'] == d])
             for rt in RTS for d in DISTANCES}
    per_rt = {f'RT60 {rt} s': group([r for r in rows if r['rt'] == rt]) for rt in RTS}
    per_d = {f'{d} m': group([r for r in rows if r['distance_m'] == d]) for d in DISTANCES}
    allg = group(rows)
    # coordinator addition (2026-12-01): angular separation target-nearest interferer, broadside vs endfire target
    for r in rows:
        a = r['mird_angles_deg']
        r['separation_deg'] = min(abs(a[0] - a[1]), abs(a[0] - a[2]))
        r['target_side'] = 'broadside (|angle| <= 45)' if abs(a[0]) <= 45 else 'endfire (|angle| > 45)'
    sep_bin = lambda v: '>= 60' if v >= 60 else str(int(v))
    per_sep = {f'separation {b} deg': group([r for r in rows if sep_bin(r['separation_deg']) == b])
               for b in ('15', '30', '45', '>= 60')}
    per_side = {k: group([r for r in rows if r['target_side'] == k])
                for k in ('broadside (|angle| <= 45)', 'endfire (|angle| > 45)')}
    per_angle = {f'target {t} deg': group([r for r in rows if r['mird_angles_deg'][0] == t]) for t in range(-90, 91, 15)
                 if any(r['mird_angles_deg'][0] == t for r in rows)}
    crit = dict(text='mean reference SI-SNRi >= 10 dB over the 240 scenes and wrong-talker rate (reference SI-SNRi < 0 dB) '
                     '<= 10 %', mean_reference_si_snri_db=allg['mean_reference_si_snri_db'],
                wrong_talker_rate=allg['wrong_talker_rate'],
                result='PASS' if allg['mean_reference_si_snri_db'] >= 10 and allg['wrong_talker_rate'] <= 0.10 else 'FAIL')
    write_json(OUT / 'scores.json', dict(written=now(), metric_code=['src.training.network_TACDeFTAN2.metrics',
                                                                     'src.training.external_baseline_common.'
                                                                     'reference_channel_paper_metrics (channel 0 = MIRD mic 1)'],
                                         all=allg, cells=cells, per_rt60=per_rt, per_distance=per_d,
                                         per_separation=per_sep, per_target_side=per_side, per_target_angle=per_angle,
                                         criterion=crit,
                                         bad_samples=dict(nan=sum(r['nan'] for r in rows), inf=sum(r['inf'] for r in rows),
                                                          clipped=sum(r['clipped_abs_ge_1'] for r in rows)),
                                         rows=rows))
    for k, v in cells.items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    for k, v in list(per_sep.items()) + list(per_side.items()):
        print(k, {a: round(b, 3) for a, b in v.items()})
    print('ALL', {a: round(b, 3) for a, b in allg.items()})
    print(crit)


def cmd_record(args):
    load = lambda n: json.loads((OUT / n).read_text()) if (OUT / n).exists() else None
    rec = dict(label='SPATEX on measured MIRD room impulse responses (semi-real: measured RIRs, convolutive mixing); not a '
                     'live recording, not the paper sets, never a Strict result',
               registration='PROTOCOL.md "Registered 2026-12-01 00:38 KST: SPATEX on measured real room impulse responses '
                            '(MIRD)" (commit 85daff05a)',
               runner=dict(file='recipes/spatex_mird_20261201.py', sha256=sha256_file(Path(__file__))),
               official_tree=dict(path=str(TREE), commit='9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05'),
               archives=load('archives.json'), convention=load('convention.json'),
               scene_settings=dict(file='outputs/spatex-mird-20261201/scene-settings.json',
                                   sha256=sha256_file(OUT / 'scene-settings.json')),
               scenes={k: v for k, v in (load('scenes.json') or {}).items() if k != 'files'},
               run={k: v for k, v in (load('run.json') or {}).items() if k != 'seconds_per_scene'},
               scores=load('scores.json'), phasecoder=load('phasecoder/results.json'),
               summary=args.summary_json and json.loads(Path(args.summary_json).read_text()), written=now())
    write_json(EVIDENCE, rec)
    print('wrote', EVIDENCE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    for n in ('archives', 'convention', 'settings', 'generate', 'run', 'score'):
        sp.add_parser(n)
    p = sp.add_parser('record')
    p.add_argument('--summary-json', default=None)
    args = ap.parse_args()
    {'archives': cmd_archives, 'convention': cmd_convention, 'settings': cmd_settings, 'generate': cmd_generate,
     'run': cmd_run, 'score': cmd_score, 'record': cmd_record}[args.cmd](args)


if __name__ == '__main__':
    main()
