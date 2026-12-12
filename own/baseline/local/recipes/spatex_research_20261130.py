"""SPATEX research path, PHASE 4 item 3 (PROTOCOL.md "Registered 2026-11-30 22:15 KST: PHASE 4", commit 45328c10d).

Functional checks of the released spatex_variable model (checkpoints/spatex_variable.pt = 85.pt) through its public
inference interface (pact.inference.load_model / extract, and the pact.infer CLI), imported unmodified from the official
tree .artifacts/src/spatex at 9d0cd2d5. No paper claim; the official-generator evaluation is NOT repeated (Track B,
VERIFIED, evidence/inputs/spatex-trackb-20261130.json). Every run uses cwd = the official tree and never writes into it
(sys.dont_write_bytecode, python -B).

Subcommands (run with the interpreter of the environment named in each line, cwd = official tree):
  interface        env/spatex (CPU, 2 threads)   input-contract checks of extract() and the pact.infer CLI
  mics             env/spatex (CPU, 2 threads)   2..8-microphone Track B scenes, fixed by name before running
  locata-run       env/spatex (CPU) or env/spatex-gpu (GPU)   public LOCATA dev Task 1/2, NAO array (benchmark2)
  speed            env/spatex (CPU) or env/spatex-gpu (GPU)   time, RTF, peak memory
  gpu-all          env/spatex-gpu: speed + locata-run (all parts) + GPU replicate of the first mic-count scenes;
                   always creates outputs/spatex-research-20261130/SPATEX_GPU_DONE at the end (never GPU_DONE)
  locata-analyze   env/spatex (CPU, 2 threads)   least-squares source-projection energies and cue checks
  record           any env                       evidence/inputs/spatex-research-20261130.json
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True   # never write __pycache__ into the official tree

PKG = Path(__file__).resolve().parents[1]
ART = (PKG / '.artifacts').resolve()
TREE = ART / 'src/spatex'
COMMIT = '9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05'
CONFIG = TREE / 'configs/spatex_variable.json'
CKPT = TREE / 'checkpoints/spatex_variable.pt'
CKPT_SHA256 = '99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815'
CONFIG_SHA256 = '0ec5d5d8f1430ad41dec9acf233f6e3d13b26816b40a909907cb8945808c18a3'
TESTSET = ART / 'outputs/spatex-trackb-20261130/Testset/seg_2s'
LOCATA = ART / 'data/locata'
OUT = ART / 'outputs/spatex-research-20261130'
EVIDENCE = PKG / 'evidence/inputs/spatex-research-20261130.json'
GPU_DONE = OUT / 'SPATEX_GPU_DONE'          # coordinator update (PHASE 5 item 4): never create GPU_DONE here
SR = 8000
SUBSETS = ('3_var_match', '4_var_unmatch')
PER_COUNT = 3                               # first 3 scenes by file name per microphone count and subset
RECS = ('dev/task1/recording1', 'dev/task1/recording2', 'dev/task1/recording3',
        'dev/task2/recording1', 'dev/task2/recording3')   # every public dev Task 1/2 recording (static sources)
PRIMARY_MICS = 8                            # NAO mics 1-8: the repository's fixed LOCATA NAO subset (first eight)
SECONDARY_MICS = 4                          # NAO mics 1-4
SWEEP_STEP = 5                              # steering sweep 0, 5, ..., 355 degrees
ROTATIONS = (90, 180, 270)                  # frame-rotation consistency check (positions rotated, az' = az - phi)
CHUNK = 2 * SR                              # 2 s, the training segment length (non-official chunking diagnostic)
LS_TAPS = 512                               # 64 ms FIR per source and channel in the projection
LS_PRE = 64                                 # taps before the direct-path peak
LS_SEARCH = (-256, 1024)                    # window of the coarse fit that locates the direct-path peak
# microphone-count grid at a fixed 6 s, then input length 2..60 s at 4 and 8 microphones (coordinator update)
SPEED_CASES_GPU = [(m, 6) for m in (2, 4, 6, 8)] + [(m, s) for m in (4, 8) for s in (2, 10, 15, 30, 60)]
SPEED_CASES_CPU = [(4, 2), (4, 6)]
GPU_BUDGET_S = 25 * 60


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=False, default=float) + '\n')
    os.replace(tmp, path)


def mem_available_gib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 2 ** 20
    return float('nan')


def guard_memory():
    if mem_available_gib() < 20:
        raise SystemExit('MemAvailable below 20 GiB: stopping (hard rule)')


def setup(threads):
    assert Path.cwd().resolve() == TREE, f'run with cwd = {TREE}'
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    import torch
    torch.set_num_threads(threads)
    return torch


def environment(torch):
    import numpy, scipy, soundfile, torchaudio
    info = dict(python=sys.version.split()[0], executable=sys.executable, torch=torch.__version__,
                torchaudio=torchaudio.__version__, numpy=numpy.__version__, scipy=scipy.__version__,
                soundfile=soundfile.__version__, threads=torch.get_num_threads(), cwd=str(Path.cwd()))
    if torch.cuda.is_available():
        info['cuda_device'] = torch.cuda.get_device_name(0)
        info['cuda_runtime'] = torch.version.cuda
    return info


def tree_state():
    head = subprocess.run(['git', '-C', str(TREE), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    status = subprocess.run(['git', '-C', str(TREE), 'status', '--short'], capture_output=True, text=True).stdout
    return dict(head=head, clean=(status.strip() == ''), status=status.strip())


def load(torch, device):
    assert sha256(CKPT) == CKPT_SHA256 and sha256(CONFIG) == CONFIG_SHA256
    from pact.inference import load_model
    return load_model(str(CONFIG), str(CKPT), device)


def extract(model, x, xyz, az, mask=None):
    """x [M,T], xyz [M,3] -> [M,T] through the official pact.inference.extract (batch of one)."""
    from pact.inference import extract as official_extract
    m = None if mask is None else mask[None]
    return official_extract(model, x[None], xyz[None], az, m)[0]


# ----------------------------------------------------------------------------------------------------------------
# Signal measures (official metric functions where they exist)
# ----------------------------------------------------------------------------------------------------------------

def level_db(x):
    """Per-channel RMS in dB re full scale 1.0; x [M,T] tensor."""
    return (20 * x.double().pow(2).mean(-1).sqrt().clamp_min(1e-12).log10()).tolist()


def spatial_pair_means(torch, pred, ref):
    """Official pairwise dILD (dB) and dIPD (rad, 256/128 STFT) averaged over all channel pairs (as metrics())."""
    from src.helpers.utils import delta_ILD, delta_IPD
    from src.training.network_TACDeFTAN2 import _spatial_metric_values
    p, r = pred[None].float().cpu(), ref[None].float().cpu()
    return dict(dILD_dB=_spatial_metric_values(delta_ILD, p, r, None)[0],
                dIPD_rad=_spatial_metric_values(delta_IPD, p, r, None, 256, 128)[0])


def ref_channel_sisnr(torch, mix, out, tgt):
    from src.helpers.utils import scale_invariant_signal_noise_ratio as si_snr
    a = float(si_snr(out[0:1].float().cpu(), tgt[0:1].float().cpu()))
    b = float(si_snr(mix[0:1].float().cpu(), tgt[0:1].float().cpu()))
    return dict(out=a, mix=b, improvement=a - b)


def bad_counts(y):
    """NaN, Inf and clipping counts (|y| >= 1.0, the PCM full scale) of one output array (torch or numpy)."""
    import numpy as np
    a = y.detach().cpu().numpy() if hasattr(y, 'detach') else np.asarray(y)
    return dict(nan=int(np.isnan(a).sum()), inf=int(np.isinf(a).sum()),
                clipped_abs_ge_1=int((np.abs(np.nan_to_num(a)) >= 1.0).sum()), samples=int(a.size),
                peak_abs=float(np.nanmax(np.abs(a))) if a.size else float('nan'))


def coattention_logits_bytes(n_mics, n_samples, win=256, hop=128, freqs=129, heads=4):
    """float32 [B=1, M, F, H, T, T] temporal co-attention logits of one DeFTAN block (network_DeFTAN2.py)."""
    rest = win - (hop + n_samples % win) % win
    frames = 1 + (n_samples + rest + 2 * hop) // hop                 # torch.stft(center=True)
    return dict(frames=frames, logits_gib=4 * n_mics * freqs * heads * frames ** 2 / 2 ** 30)


def basic_checks(torch, x, y):
    yd = y.double()
    lx, ly = level_db(x), level_db(y)
    return dict(input_shape=list(x.shape), output_shape=list(y.shape), finite=bool(torch.isfinite(y).all()),
                nan=int(torch.isnan(y).sum()), inf=int(torch.isinf(y).sum()),
                clipped_abs_ge_1=int((y.abs() >= 1.0).sum()),
                input_level_db=lx, output_level_db=ly,
                output_minus_input_db=[b - a for a, b in zip(lx, ly)],
                input_peak=float(x.abs().max()), output_peak=float(yd.abs().max()),
                output_dc_rel=float((yd.mean(-1).abs() / yd.pow(2).mean(-1).sqrt().clamp_min(1e-12)).max()))


# ----------------------------------------------------------------------------------------------------------------
# interface
# ----------------------------------------------------------------------------------------------------------------

def cmd_interface(args):
    torch = setup(2)
    import numpy as np
    import soundfile as sf
    import torchaudio
    model = load(torch, 'cpu')
    out_dir = OUT / 'interface'
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = select_scenes()[('3_var_match', 4)][0]          # first 4-microphone matched scene by name
    sub_dir = TESTSET / '3_var_match'
    mix, sr = torchaudio.load(str(sub_dir / 'mixture' / f'{stem}.wav'))
    meta = json.loads((sub_dir / 'meta' / f'{stem}.json').read_text())
    xyz = torch.tensor(meta['mic_xyz'], dtype=torch.float32)
    az = float(meta['azim_deg'])
    res = dict(scene=f'3_var_match/{stem}', sample_rate=sr, azimuth_deg=az, errors={}, invariances={})

    def expect_error(name, fn):
        try:
            fn()
            res['errors'][name] = dict(raised=False)
        except Exception as e:                                   # noqa: BLE001 - recording the contract
            res['errors'][name] = dict(raised=True, type=type(e).__name__, message=str(e))

    def lin(m):
        return torch.stack([torch.arange(m) * 0.04 - 0.02 * (m - 1), torch.zeros(m), torch.zeros(m)], -1)

    tile = lambda m: mix[torch.arange(m) % mix.shape[0]]
    expect_error('1_microphone', lambda: extract(model, mix[:1], xyz[:1], az))
    expect_error('9_microphones', lambda: extract(model, tile(9), lin(9), az))
    expect_error('12_microphones', lambda: extract(model, tile(12), lin(12), az))
    expect_error('T_255_samples', lambda: extract(model, mix[:, :255], xyz, az))
    bad = mix.clone(); bad[0, 100] = float('nan')
    expect_error('nan_in_waveform', lambda: extract(model, bad, xyz, az))
    expect_error('non_binary_mask', lambda: extract(model, mix, xyz, az, torch.tensor([1, 1, 0.5, 1])))
    expect_error('one_valid_mic_in_mask', lambda: extract(model, mix, xyz, az, torch.tensor([1., 0, 0, 0])))
    expect_error('xyz_shape_Mx2', lambda: extract(model, mix, xyz[:, :2], az))
    expect_error('azimuth_nan', lambda: extract(model, mix, xyz, float('nan')))

    t0 = time.perf_counter()
    y = extract(model, mix, xyz, az)
    res['seconds_cpu_2threads_one_call'] = time.perf_counter() - t0
    res['shapes'] = dict(input=list(mix.shape), output=list(y.shape), xyz=list(xyz.shape))

    def rel(a, b):
        return float((a - b).abs().max() / b.abs().max())

    for T in (256, 12345, 16001):
        x = mix[:, :T] if T <= mix.shape[1] else torch.cat([mix, mix], 1)[:, :T]
        res['invariances'][f'length_{T}'] = dict(output_shape=list(extract(model, x, xyz, az).shape))
    res['invariances']['scale_0.01'] = dict(rel_max_diff=rel(extract(model, 0.01 * mix, xyz, az), 0.01 * y))
    res['invariances']['scale_10'] = dict(rel_max_diff=rel(extract(model, 10 * mix, xyz, az), 10 * y))
    res['invariances']['translate_xyz_(1,-2,0.5)m'] = dict(
        rel_max_diff=rel(extract(model, mix, xyz + torch.tensor([1.0, -2.0, 0.5]), az), y))
    base30 = extract(model, mix, xyz, 30.0)
    for a in (30.4, 29.6, 30.6, -330.0, 390.0):
        res['invariances'][f'azimuth_{a}_vs_30'] = dict(rel_max_diff=rel(extract(model, mix, xyz, a), base30))
    res['invariances']['azimuth_plus_180_vs_true'] = dict(rel_max_diff=rel(extract(model, mix, xyz, az + 180), y))

    # The official CLI (python -m pact.infer): 8 kHz WAV + geometry JSON; and its 8 kHz-only check.
    geom = out_dir / 'geometry.json'
    geom.write_text(json.dumps(dict(mic_xyz=meta['mic_xyz'])) + '\n')
    cli_out = out_dir / 'cli_output.wav'
    if cli_out.exists():
        cli_out.unlink()
    envv = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    base_cmd = [sys.executable, '-B', '-m', 'pact.infer', '--config', str(CONFIG), '--checkpoint', str(CKPT),
                '--geometry', str(geom), '--azimuth', repr(az), '--device', 'cpu']
    p = subprocess.run(base_cmd + ['--mixture', str(sub_dir / 'mixture' / f'{stem}.wav'), '--output', str(cli_out)],
                       capture_output=True, text=True, env=envv, cwd=str(TREE))
    w, wsr = sf.read(str(cli_out), dtype='float32', always_2d=True)
    info = sf.info(str(cli_out))
    res['cli'] = dict(exit=p.returncode, stdout=p.stdout.strip(), output_sr=wsr, output_shape=list(w.shape),
                      output_subtype=info.subtype,
                      rel_max_diff_vs_extract=rel(torch.from_numpy(w.T.copy()), y))
    wav48 = out_dir / 'mixture_declared_48k.wav'
    sf.write(str(wav48), mix.numpy().T, 48000, subtype='FLOAT')
    p2 = subprocess.run(base_cmd + ['--mixture', str(wav48), '--output', str(out_dir / 'never.wav')],
                        capture_output=True, text=True, env=envv, cwd=str(TREE))
    res['cli_48k'] = dict(exit=p2.returncode, stderr_last=p2.stderr.strip().splitlines()[-1],
                          output_written=(out_dir / 'never.wav').exists())
    p3 = subprocess.run(base_cmd + ['--mixture', str(sub_dir / 'mixture' / f'{stem}.wav'), '--output', str(cli_out)],
                        capture_output=True, text=True, env=envv, cwd=str(TREE))
    res['cli_existing_output'] = dict(exit=p3.returncode, stderr_last=p3.stderr.strip().splitlines()[-1])
    res['environment'] = environment(torch)
    res['tree'] = tree_state()
    res['finished'] = now()
    write_json(OUT / 'interface.json', res)
    print(json.dumps(res, indent=1, default=float))


# ----------------------------------------------------------------------------------------------------------------
# mics
# ----------------------------------------------------------------------------------------------------------------

def select_scenes():
    """First PER_COUNT scenes by file name for every microphone count 2..8 in each variable-array subset."""
    sel = {}
    for sub in SUBSETS:
        counts = {n: [] for n in range(2, 9)}
        for p in sorted((TESTSET / sub / 'meta').glob('*.json')):
            n = json.loads(p.read_text())['n_valid_mics']
            if len(counts[n]) < PER_COUNT:
                counts[n].append(p.stem)
            if all(len(v) == PER_COUNT for v in counts.values()):
                break
        for n, stems in counts.items():
            assert len(stems) == PER_COUNT, (sub, n)
            sel[(sub, n)] = stems
    return sel


def load_scene(torch, sub, stem):
    import torchaudio
    d = TESTSET / sub
    mix, sr = torchaudio.load(str(d / 'mixture' / f'{stem}.wav'))     # as SavedTSETestset._load_audio
    tgt, _ = torchaudio.load(str(d / 'target' / f'{stem}.wav'))
    meta = json.loads((d / 'meta' / f'{stem}.json').read_text())
    assert sr == SR and mix.shape == tgt.shape and mix.shape[0] == meta['n_valid_mics']
    return mix, tgt, torch.tensor(meta['mic_xyz'], dtype=torch.float32), float(meta['azim_deg']), meta


def cmd_mics(args):
    torch = setup(2)
    import soundfile as sf
    model = load(torch, 'cpu')
    sel = select_scenes()
    rows = []
    for (sub, n), stems in sel.items():
        for i, stem in enumerate(stems):
            guard_memory()
            mix, tgt, xyz, az, meta = load_scene(torch, sub, stem)
            t0 = time.perf_counter()
            y = extract(model, mix, xyz, az)
            dt = time.perf_counter() - t0
            row = dict(subset=sub, scene=stem, n_mics=n, geometry=meta['geometry_type'], azimuth_deg=az,
                       aperture_m=float(torch.cdist(xyz, xyz).max()), seconds_cpu=dt,
                       **basic_checks(torch, mix, y))
            lt = level_db(tgt)
            row['reference_level_db'] = lt
            row['output_minus_reference_db'] = [b - a for a, b in zip(lt, row['output_level_db'])]
            row['cues_output_vs_reference'] = spatial_pair_means(torch, y, tgt)
            row['cues_mixture_vs_reference'] = spatial_pair_means(torch, mix, tgt)
            row['cues_output_vs_mixture'] = spatial_pair_means(torch, y, mix)
            row['sanity_ref_channel_si_snr_db'] = ref_channel_sisnr(torch, mix, y, tgt)
            if i == 0:
                # padded 8-slot call (run_testsets layout) and channel reversal must give the same channels
                x8 = torch.zeros(8, mix.shape[1]); x8[:n] = mix
                p8 = torch.zeros(8, 3); p8[:n] = xyz
                mask = torch.zeros(8); mask[:n] = 1
                y8 = extract(model, x8, p8, az, mask)
                row['padded_8_slots'] = dict(rel_max_diff=float((y8[:n] - y).abs().max() / y.abs().max()),
                                             padded_slots_all_zero=bool((y8[n:] == 0).all()))
                perm = torch.arange(n - 1, -1, -1)
                yp = extract(model, mix[perm], xyz[perm], az)
                row['channel_reversal'] = dict(rel_max_diff=float((yp - y[perm]).abs().max() / y.abs().max()))
            out = OUT / 'mics' / sub / f'{stem}.wav'
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out), y.numpy().T, SR, subtype='FLOAT')
            row['output_wav'] = str(out.relative_to(ART))
            rows.append(row)
            print(sub, stem, n, f'{dt:.1f}s', row['finite'], round(row['cues_output_vs_reference']['dILD_dB'], 3),
                  round(row['sanity_ref_channel_si_snr_db']['improvement'], 2), flush=True)
    res = dict(selection_rule=f'first {PER_COUNT} scenes by file name per microphone count 2..8 in {list(SUBSETS)}',
               selection={f'{s}/{n}': v for (s, n), v in sel.items()}, rows=rows,
               environment=environment(torch), tree=tree_state(), finished=now())
    write_json(OUT / 'mics.json', res)


def cmd_rotation_synthetic(args):
    """Added after the LOCATA frame-rotation diagnostic: the same physical scene described in a coordinate frame
    rotated about z (positions rotated by phi, azimuth az - phi) on the first official-generator scene per
    (subset, microphone count). An ideal direction-conditioned model gives the same output in every frame."""
    torch = setup(2)
    import numpy as np
    model = load(torch, 'cpu')
    rows = []
    for (sub, n), stems in select_scenes().items():
        guard_memory()
        mix, tgt, xyz, az, meta = load_scene(torch, sub, stems[0])
        y0 = extract(model, mix, xyz, az)
        base = ref_channel_sisnr(torch, mix, y0, tgt)
        row = dict(subset=sub, scene=stems[0], n_mics=n, geometry=meta['geometry_type'], azimuth_deg=az,
                   si_snri_unrotated=base['improvement'], rotations=[])
        for phi in ROTATIONS:
            xr = torch.tensor(rotate_z(xyz.numpy().astype(np.float64), phi), dtype=torch.float32)
            y = extract(model, mix, xr, (az - phi) % 360)
            r = ref_channel_sisnr(torch, mix, y, tgt)
            row['rotations'].append(dict(rotation_deg=phi, si_snri=r['improvement'],
                                         snr_vs_unrotated_db=float(10 * torch.log10(
                                             y0.double().pow(2).sum() / (y - y0).double().pow(2).sum())),
                                         **bad_counts(y)))
        rows.append(row)
        print(sub, stems[0], n, meta['geometry_type'], round(base['improvement'], 2),
              [(r['rotation_deg'], round(r['si_snri'], 2), round(r['snr_vs_unrotated_db'], 1)) for r in row['rotations']],
              flush=True)
    write_json(OUT / 'rotation-synthetic.json', dict(rows=rows, environment=environment(torch), finished=now()))


# ----------------------------------------------------------------------------------------------------------------
# LOCATA
# ----------------------------------------------------------------------------------------------------------------

def read_table(path):
    import numpy as np
    with open(path) as f:
        header = f.readline().split()
    a = np.loadtxt(path, skiprows=1, ndmin=2)
    return {k: a[:, i] for i, k in enumerate(header)}


def locata_manifest():
    return {r['file']: r['sha256'] for r in json.loads((LOCATA / 'manifest.json').read_text())}


def load_recording(torch, rec, check_hashes=True):
    import numpy as np
    import soundfile as sf
    import torchaudio
    d = LOCATA / rec / 'benchmark2'
    manifest = locata_manifest() if check_hashes else {}
    used = {}

    def path(name):
        p = d / name
        if check_hashes:
            key = f'{rec}/benchmark2/{name}'
            got = sha256(p)
            assert manifest[key] == got, key
            used[key] = got
        return p

    a, sr = sf.read(str(path('audio_array_benchmark2.wav')), dtype='float64', always_2d=True)
    assert sr == 48000 and a.shape[1] == 12
    arr = read_table(path('position_array_benchmark2.txt'))
    R = np.stack([arr[f'rotation_{i}{j}'] for i in (1, 2, 3) for j in (1, 2, 3)], -1).reshape(-1, 3, 3)
    p = np.column_stack([arr[k] for k in 'xyz'])
    mw = np.stack([np.column_stack([arr[f'mic{i}_{k}'] for k in 'xyz']) for i in range(1, 13)], 1)
    local = np.einsum('tji,tmj->tmi', R, mw - p[:, None])        # get_truth.m: R' (mic - p)
    rigid = float(np.abs(local - local.mean(0)).max())
    static = float(max(np.abs(R - R[0]).max(), np.abs(p - p[0]).max()))
    assert rigid < 1e-9 and static < 1e-9
    mic_local = local.mean(0)
    names = sorted(f.name[len('position_source_'):-4] for f in d.glob('position_source_*.txt'))
    src_local, sigs, vad = [], [], []
    for name in names:
        s = read_table(path(f'position_source_{name}.txt'))
        h = np.column_stack([s[k] for k in 'xyz'])
        assert np.abs(h - h[0]).max() < 1e-9
        src_local.append(R[0].T @ (h[0] - p[0]))                     # get_truth.m: R' (h - p)
        x, ssr = sf.read(str(path(f'audio_source_{name}.wav')), dtype='float64')
        assert ssr == 48000 and x.ndim == 1 and len(x) == len(a)
        sigs.append(x)
        vad.append(np.loadtxt(path(f'VAD_benchmark2_{name}.txt'), skiprows=1))
    rs = torchaudio.transforms.Resample(48000, SR)                    # the resampler class of dataset._load_wav
    x8 = rs(torch.from_numpy(a.T.astype(np.float32).copy()))
    s8 = rs(torch.from_numpy(np.stack(sigs).astype(np.float32)))
    return dict(rec=rec, x8=x8, s8=s8, names=names, mic_local=mic_local, src_local=np.stack(src_local),
                vad48=np.stack(vad), n48=len(a), rigid_dev=rigid, files=used)


def direction(src_local, mic_subset):
    import numpy as np
    d = src_local - mic_subset.mean(0)
    return dict(azimuth_deg=float(np.degrees(np.arctan2(d[0], d[1])) % 360),
                elevation_deg=float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))),
                distance_m=float(np.linalg.norm(d)))


def rotate_z(xyz, phi_deg):
    import numpy as np
    c, s = math.cos(math.radians(phi_deg)), math.sin(math.radians(phi_deg))
    return xyz @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T


def cmd_locata_run(args, model=None, torch=None, budget_end=None):
    import numpy as np
    if torch is None:
        torch = setup(args.threads)
    device = args.device
    if model is None:
        model = load(torch, device)
    parts = set(args.parts.split(','))
    tag = 'gpu' if device.startswith('cuda') else 'cpu'
    res = dict(device=device, parts=sorted(parts), recordings={}, environment=environment(torch))

    def run(x, xyz, az):
        y = extract(model, x.to(device), torch.as_tensor(xyz, dtype=torch.float32).to(device), az)
        return y.float().cpu()

    if 'max_mics' in parts:
        rec = load_recording(torch, 'dev/task2/recording1')
        try:
            run(rec['x8'], rec['mic_local'], 0.0)
            res['twelve_mics'] = dict(raised=False)
        except Exception as e:                                       # noqa: BLE001
            res['twelve_mics'] = dict(raised=True, type=type(e).__name__, message=str(e))
    for recname in RECS:
        if budget_end and time.time() > budget_end:
            res['stopped_by_budget'] = recname
            break
        guard_memory()
        rec = load_recording(torch, recname)
        x8, K = rec['x8'], len(rec['names'])
        geo8, geo4 = rec['mic_local'][:PRIMARY_MICS], rec['mic_local'][:SECONDARY_MICS]
        dirs8 = [direction(v, geo8) for v in rec['src_local']]
        dirs4 = [direction(v, geo4) for v in rec['src_local']]
        info = dict(sources=rec['names'], directions_mics1_8=dirs8, directions_mics1_4=dirs4,
                    samples_8k=int(x8.shape[1]), seconds=x8.shape[1] / SR, mic_local_m=rec['mic_local'].tolist(),
                    rigid_geometry_max_dev_m=rec['rigid_dev'], files_sha256=rec['files'], timings={})
        store = {}
        if 'primary' in parts:
            ys, ts = [], []
            for k in range(K):
                t0 = time.perf_counter(); ys.append(run(x8[:PRIMARY_MICS], geo8, dirs8[k]['azimuth_deg']))
                ts.append(time.perf_counter() - t0)
            store['primary'] = torch.stack(ys).numpy()
            info['timings']['primary_s'] = ts
        if 'mics4' in parts:
            store['mics4'] = torch.stack([run(x8[:SECONDARY_MICS], geo4, dirs4[k]['azimuth_deg'])
                                          for k in range(K)]).numpy()
        if 'sweep' in parts:
            t0 = time.perf_counter()
            store['sweep'] = torch.stack([run(x8[:PRIMARY_MICS], geo8, float(a))
                                          for a in range(0, 360, SWEEP_STEP)]).numpy()
            info['timings']['sweep_s'] = time.perf_counter() - t0
        if 'rotation' in parts:
            store['rotation'] = torch.stack([torch.stack([
                run(x8[:PRIMARY_MICS], rotate_z(geo8, phi), (dirs8[k]['azimuth_deg'] - phi) % 360)
                for phi in ROTATIONS]) for k in range(K)]).numpy()
        if 'chunked' in parts:
            n = x8.shape[1]
            bounds = list(range(0, n, CHUNK)) + [n]
            if bounds[-1] - bounds[-2] < 256:
                bounds.pop(-2)
            ys = []
            for k in range(K):
                ys.append(torch.cat([run(x8[:PRIMARY_MICS, a:b], geo8, dirs8[k]['azimuth_deg'])
                                     for a, b in zip(bounds[:-1], bounds[1:])], -1))
            store['chunked'] = torch.stack(ys).numpy()
            info['chunk_bounds'] = bounds
        out = OUT / 'locata' / recname.replace('/', '_') / f'{tag}.npz'
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **store)
        info['outputs'] = {k: dict(shape=list(v.shape), finite=bool(np.isfinite(v).all()), **bad_counts(v))
                           for k, v in store.items()}
        info['npz'] = str(out.relative_to(ART))
        res['recordings'][recname] = info
        print(recname, {k: v.shape for k, v in store.items()}, info['timings'], flush=True)
    res['finished'] = now()
    write_json(OUT / f'locata-run-{tag}.json', res)
    return res


# ----------------------------------------------------------------------------------------------------------------
# speed
# ----------------------------------------------------------------------------------------------------------------

class SmiSampler:
    """Streams nvidia-smi per-process memory (MiB) every 100 ms; peak for this process inside a time window."""

    def __init__(self):
        self.samples = []
        self.proc = subprocess.Popen(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                      '--format=csv,noheader,nounits', '-lms', '100'],
                                     stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 2 and parts[0].isdigit() and parts[0] == str(os.getpid()):
                self.samples.append((time.monotonic(), int(parts[1])))

    def peak(self, t0, t1):
        vals = [m for t, m in self.samples if t0 <= t <= t1]
        return max(vals) if vals else None

    def stop(self):
        self.proc.terminate()


def device_used_mib():
    q = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True).stdout.strip().split(',')
    return dict(used=int(q[0]), total=int(q[1]))


def cmd_speed(args, model=None, torch=None, budget_end=None):
    if torch is None:
        torch = setup(args.threads)
    device = args.device
    cuda = device.startswith('cuda')
    cases = SPEED_CASES_GPU if cuda else SPEED_CASES_CPU
    res = dict(device=device, reps=args.reps, cases=[], environment=environment(torch))
    smi = None
    if cuda:
        res['device_memory_before_load_mib' if model is None else 'device_memory_model_loaded_mib'] = device_used_mib()
        smi = SmiSampler()
        time.sleep(0.5)
    if model is None:
        model = load(torch, device)
    if cuda:
        torch.cuda.synchronize()
        res['after_model_load'] = dict(allocated_mib=torch.cuda.memory_allocated() / 2 ** 20)
    g = torch.Generator().manual_seed(0)
    t0 = time.perf_counter()
    w = extract(model, (torch.randn(4, 2 * SR, generator=g) * 0.05).to(device),
                torch.stack([torch.arange(4) * 0.04, torch.zeros(4), torch.zeros(4)], -1).to(device), 30.0)
    if cuda:
        torch.cuda.synchronize()
    res['global_warmup_s'] = time.perf_counter() - t0
    del w
    for m, sec in cases:
        if budget_end and time.time() > budget_end:
            res['stopped_by_budget'] = [m, sec]
            break
        guard_memory()
        T = int(sec * SR)
        x = torch.randn(m, T, generator=g) * 0.05
        xyz = torch.stack([torch.arange(m) * 0.04, torch.zeros(m), torch.zeros(m)], -1)
        row = dict(n_mics=m, seconds_audio=sec, samples=T, predicted=coattention_logits_bytes(m, T))
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t_case = time.monotonic()
        ru0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        try:
            xd = x.to(device)
            pd = xyz.to(device)
            times = []
            for r in range(args.reps + 1):                      # first call = warm-up, reported separately
                if cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                y = extract(model, xd, pd, 30.0)
                if cuda:
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            row.update(first_call_s=times[0], times_s=times[1:], median_s=sorted(times[1:])[len(times[1:]) // 2],
                       rtf=sorted(times[1:])[len(times[1:]) // 2] / sec, output_shape=list(y.shape),
                       finite=bool(torch.isfinite(y).all()), **bad_counts(y))
            del y
        except (torch.cuda.OutOfMemoryError if cuda else MemoryError) as e:
            row['out_of_memory'] = str(e).split('\n')[0][:400]
        if cuda:
            torch.cuda.synchronize()
            row['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
            row['peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2 ** 20
            time.sleep(0.35)
            row['nvidia_smi_process_peak_mib'] = smi.peak(t_case, time.monotonic())
            torch.cuda.empty_cache()
        else:
            row['ru_maxrss_mib_after'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            row['ru_maxrss_mib_before'] = ru0 / 1024
        res['cases'].append(row)
        print(json.dumps(row, default=float), flush=True)
    if smi:
        smi.stop()
    res['finished'] = now()
    tag = 'gpu' if cuda else 'cpu'
    write_json(OUT / f'speed-{tag}.json', res)
    return res


# ----------------------------------------------------------------------------------------------------------------
# GPU session
# ----------------------------------------------------------------------------------------------------------------

def cmd_gpu_all(args):
    import numpy as np
    t_start = time.time()
    budget_end = t_start + GPU_BUDGET_S
    log = dict(started=now(), steps=[])
    try:
        torch = setup(1)
        assert torch.cuda.is_available()
        log['device_memory_at_start_mib'] = device_used_mib()
        model = load(torch, 'cuda:0')
        ns = argparse.Namespace(device='cuda:0', threads=1, reps=5,
                                parts='primary,max_mics,mics4,sweep,rotation,chunked')
        for name, fn in (('speed', cmd_speed), ('locata', cmd_locata_run)):
            t0 = time.time()
            try:
                fn(ns, model=model, torch=torch, budget_end=budget_end)
                log['steps'].append(dict(step=name, ok=True, seconds=time.time() - t0))
            except Exception as e:                                   # noqa: BLE001
                log['steps'].append(dict(step=name, ok=False, error=repr(e)[:500], seconds=time.time() - t0))
        # GPU replicate of the first scene per (subset, microphone count): CPU/GPU agreement
        t0 = time.time()
        rep = {}
        for (sub, n), stems in select_scenes().items():
            mix, tgt, xyz, az, meta = load_scene(torch, sub, stems[0])
            rep[f'{sub}/{stems[0]}'] = extract(model, mix.cuda(), xyz.cuda(), az).float().cpu().numpy()
        np.savez(OUT / 'mics-gpu-replicate.npz', **rep)
        log['steps'].append(dict(step='mics_gpu_replicate', ok=True, seconds=time.time() - t0, scenes=sorted(rep)))
    finally:
        log['finished'] = now()
        log['gpu_seconds_total'] = time.time() - t_start
        write_json(OUT / 'gpu-session.json', log)
        GPU_DONE.parent.mkdir(parents=True, exist_ok=True)
        GPU_DONE.touch()
        print('SPATEX_GPU_DONE', GPU_DONE, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# LOCATA analysis (CPU): least-squares projection of each signal on the dry loudspeaker signals
# ----------------------------------------------------------------------------------------------------------------

def shifted_design(s, lags):
    """Columns s[t - l] for l in lags (zero outside), t in [0, N)."""
    import numpy as np
    N = len(s)
    D = np.zeros((N, len(lags)))
    for j, l in enumerate(lags):
        if l >= 0:
            D[l:, j] = s[:N - l]
        else:
            D[:N + l, j] = s[-l:]
    return D


class Projector:
    """Joint FIR least squares z_m ~ sum_k g_km * s_k, with a per-source tap window located on the INPUT."""

    def __init__(self, s, ref_channel):
        import numpy as np
        self.K, self.N = s.shape
        coarse = np.arange(*LS_SEARCH)
        self.peak_lag = []
        for k in range(self.K):                                       # coarse per-source fit (peak location only)
            Dc = shifted_design(s[k], coarse)
            g = np.linalg.solve(Dc.T @ Dc + 1e-9 * np.eye(len(coarse)) * (s[k] ** 2).sum(), Dc.T @ ref_channel)
            self.peak_lag.append(int(coarse[np.argmax(np.abs(g))]))
            del Dc
        self.lags = [np.arange(p - LS_PRE, p - LS_PRE + LS_TAPS) for p in self.peak_lag]
        self.D = np.concatenate([shifted_design(s[k], self.lags[k]) for k in range(self.K)], 1)
        self.A = self.D.T @ self.D
        self.cho = np.linalg.cholesky(self.A + 1e-9 * np.trace(self.A) / len(self.A) * np.eye(len(self.A)))

    def components(self, z):
        """z [M,N] -> fitted components [K,M,N] and residual [M,N]."""
        import numpy as np
        from scipy.linalg import cho_solve
        B = self.D.T @ z.T                                            # [KL, M]
        G = cho_solve((self.cho, True), B)
        comps = np.stack([self.D[:, k * LS_TAPS:(k + 1) * LS_TAPS] @ G[k * LS_TAPS:(k + 1) * LS_TAPS]
                          for k in range(self.K)])                    # [K, N, M]
        comps = comps.transpose(0, 2, 1)
        return comps, z - comps.sum(0)


def energy_summary(comps, resid, z, target):
    import numpy as np
    db = lambda v: float(10 * np.log10(max(v, 1e-30)))
    e = [float((c ** 2).sum()) for c in comps]
    er, et = float((resid ** 2).sum()), float((z ** 2).sum())
    out = dict(source_energy_db=[db(v) for v in e], residual_db=db(er), total_db=db(et),
               target_to_rest_db=db(e[target]) - db(et - e[target]),
               target_share_of_total=e[target] / et)
    if len(e) > 1:
        out['target_to_interferers_db'] = db(e[target]) - db(sum(v for i, v in enumerate(e) if i != target))
    return out


def cmd_locata_analyze(args):
    torch = setup(2)
    import numpy as np
    run_cpu = json.loads((OUT / 'locata-run-cpu.json').read_text())
    run_gpu = json.loads((OUT / 'locata-run-gpu.json').read_text()) if (OUT / 'locata-run-gpu.json').exists() else None
    res = dict(method=(f'joint least-squares FIR projection of every signal on the dry loudspeaker signals '
                       f'(audio_source_*.wav, resampled with the same torchaudio Resample): per source {LS_TAPS} taps '
                       f'(64 ms) starting {LS_PRE} taps before the direct-path peak, the peak located once per '
                       f'recording by a coarse fit of input mic 1 over lags {LS_SEARCH} (model-independent); '
                       'energies summed over the channels used; residual = everything not explained '
                       '(late reverberation beyond 64 ms, NAO fan/ambient noise, model artefacts). Null control: the '
                       'same fit with the target dry signal circularly shifted by half its length.'),
               recordings={})
    for recname in RECS:
        guard_memory()
        rec = load_recording(torch, recname, check_hashes=False)
        tag = recname.replace('/', '_')
        x8 = rec['x8'].double().numpy()
        s = rec['s8'].double().numpy()
        K = len(rec['names'])
        cpu = np.load(OUT / 'locata' / tag / 'cpu.npz')
        gpu = np.load(OUT / 'locata' / tag / 'gpu.npz') if (OUT / 'locata' / tag / 'gpu.npz').exists() else None
        proj = Projector(s, x8[0])
        null = Projector(np.stack([np.roll(s[0], len(s[0]) // 2)] + [s[k] for k in range(1, K)]), x8[0])
        info = dict(peak_lag_samples=proj.peak_lag, targets={})
        xin = x8[:PRIMARY_MICS]
        cin, rin = proj.components(xin)
        info['input_mics1_8'] = energy_summary(cin, rin, xin, 0)
        cnull, rnull = null.components(xin)
        info['null_control_input_db_re_total'] = float(10 * np.log10((cnull[0] ** 2).sum() / (xin ** 2).sum()))
        x4 = x8[:SECONDARY_MICS]
        cin4, rin4 = proj.components(x4)
        # Model-independent check of truth, geometry and azimuth convention: the official SRP-PHAT of
        # src.training.eval_doa_preservation (README defaults, sign=+1) on the input and on each source's fitted image.
        from src.training.eval_doa_preservation import estimate_doa_srp_phat
        srp = lambda z: estimate_doa_srp_phat(z, geo8, SR)
        geo8 = rec['mic_local'][:PRIMARY_MICS]
        true8 = [direction(v, geo8)['azimuth_deg'] for v in rec['src_local']]
        circ = lambda a, b: float(abs((a - b + 180) % 360 - 180))
        info['srp_phat_input_raw'] = dict(est_azimuth_deg=srp(xin)['est_azim_deg'])
        info['srp_phat_input_source_images'] = [
            dict(source=rec['names'][k], true_azimuth_deg=true8[k], est_azimuth_deg=srp(cin[k])['est_azim_deg'],
                 error_deg=circ(srp(cin[k])['est_azim_deg'], true8[k])) for k in range(K)]
        for k in range(K):
            t = dict(source=rec['names'][k])
            y = cpu['primary'][k].astype(np.float64)
            cy, ry = proj.components(y)
            e_srp = srp(y)
            t['srp_phat_output'] = dict(est_azimuth_deg=e_srp.get('est_azim_deg'),
                                        error_to_target_deg=circ(e_srp.get('est_azim_deg', float('nan')), true8[k]),
                                        error_to_each_source_deg=[circ(e_srp.get('est_azim_deg', float('nan')), a)
                                                                  for a in true8])
            ein, eout = energy_summary(cin, rin, xin, k), energy_summary(cy, ry, y, k)
            t['input'] = ein
            t['output_cpu'] = eout
            t['output_minus_input_db'] = dict(
                target=eout['source_energy_db'][k] - ein['source_energy_db'][k],
                residual=eout['residual_db'] - ein['residual_db'], total=eout['total_db'] - ein['total_db'],
                target_to_rest=eout['target_to_rest_db'] - ein['target_to_rest_db'])
            if K > 1:
                t['output_minus_input_db']['interferers'] = [eout['source_energy_db'][i] - ein['source_energy_db'][i]
                                                             for i in range(K) if i != k]
                t['output_minus_input_db']['target_to_interferers'] = (eout['target_to_interferers_db']
                                                                       - ein['target_to_interferers_db'])
            cnull_y, _ = null.components(y) if k == 0 else (None, None)
            if k == 0:
                t['null_control_output_db_re_total'] = float(10 * np.log10((cnull_y[0] ** 2).sum() / (y ** 2).sum()))
            yt, xt = torch.from_numpy(cy[k]), torch.from_numpy(cin[k])
            t['cues_output_target_component_vs_input_target_component'] = spatial_pair_means(torch, yt, xt)
            t['cues_output_vs_input_target_component'] = spatial_pair_means(torch, torch.from_numpy(y), xt)
            t['cues_input_vs_input_target_component'] = spatial_pair_means(torch, torch.from_numpy(xin), xt)
            t['levels'] = basic_checks(torch, torch.from_numpy(xin).float(), torch.from_numpy(y).float())
            # frame-wise envelope: output follows the target's activity
            fr = 256
            n = (y.shape[1] // fr) * fr
            env = lambda z: 10 * np.log10((z[:, :n] ** 2).sum(0).reshape(-1, fr).sum(1) + 1e-20)
            t['envelope_corr_output_vs_input_target_component'] = float(np.corrcoef(env(y), env(cin[k]))[0, 1])
            t['envelope_corr_input_vs_input_target_component'] = float(np.corrcoef(env(xin), env(cin[k]))[0, 1])
            if gpu is not None:
                yg = gpu['primary'][k].astype(np.float64)
                t['gpu_vs_cpu'] = dict(rel_max_diff=float(np.abs(yg - y).max() / np.abs(y).max()),
                                       snr_db=float(10 * np.log10((y ** 2).sum() / ((yg - y) ** 2).sum())))
                for key, sig, cin_, rin_, xin_ in (('mics4', gpu['mics4'][k], cin4, rin4, x4),
                                                   ('chunked_2s', gpu['chunked'][k], cin, rin, xin)):
                    z = sig.astype(np.float64)
                    cz, rz = proj.components(z)
                    e_in, e_z = energy_summary(cin_, rin_, xin_, k), energy_summary(cz, rz, z, k)
                    d = dict(target=e_z['source_energy_db'][k] - e_in['source_energy_db'][k],
                             target_to_rest=e_z['target_to_rest_db'] - e_in['target_to_rest_db'])
                    if K > 1:
                        d['target_to_interferers'] = e_z['target_to_interferers_db'] - e_in['target_to_interferers_db']
                    t[key] = dict(output=e_z, output_minus_input_db=d)
                t['chunked_2s']['vs_whole_snr_db'] = float(
                    10 * np.log10((yg ** 2).sum() / ((gpu['chunked'][k] - yg) ** 2).sum()))
                rots = []
                for j, phi in enumerate(ROTATIONS):
                    z = gpu['rotation'][k, j].astype(np.float64)
                    cz, rz = proj.components(z)
                    e_z = energy_summary(cz, rz, z, k)
                    rots.append(dict(rotation_deg=phi, snr_vs_unrotated_db=float(
                        10 * np.log10((yg ** 2).sum() / ((z - yg) ** 2).sum())),
                        target_to_rest_minus_input_db=e_z['target_to_rest_db'] - ein['target_to_rest_db'],
                        target_to_interferers_minus_input_db=(e_z.get('target_to_interferers_db', float('nan'))
                                                              - ein.get('target_to_interferers_db', float('nan')))))
                t['frame_rotation'] = rots
            info['targets'][rec['names'][k]] = t
        if gpu is not None:
            sweep = []
            for j, a in enumerate(range(0, 360, SWEEP_STEP)):
                z = gpu['sweep'][j].astype(np.float64)
                cz, rz = proj.components(z)
                sweep.append(dict(azimuth_deg=a, source_energy_db=[float(10 * np.log10((c ** 2).sum())) for c in cz],
                                  residual_db=float(10 * np.log10((rz ** 2).sum())),
                                  total_db=float(10 * np.log10((z ** 2).sum()))))
            info['sweep'] = sweep
            true_az = [d['azimuth_deg'] for d in run_cpu['recordings'][recname]['directions_mics1_8']]
            summ = []
            for k in range(K):
                curve = np.array([r['source_energy_db'][k] for r in sweep])
                az = np.arange(0, 360, SWEEP_STEP)
                circ = lambda a, b: float(abs((a - b + 180) % 360 - 180))
                own = int(np.argmin([circ(a, true_az[k]) for a in az]))
                opp = int(np.argmin([circ(a, true_az[k] + 180) for a in az]))
                summ.append(dict(source=rec['names'][k], true_azimuth_deg=true_az[k],
                                 argmax_azimuth_deg=int(az[np.argmax(curve)]),
                                 argmax_error_deg=circ(az[np.argmax(curve)], true_az[k]),
                                 energy_at_true_db_re_input=float(curve[own] - info['input_mics1_8']['source_energy_db'][k]),
                                 energy_at_opposite_db_re_input=float(curve[opp] - info['input_mics1_8']['source_energy_db'][k]),
                                 min_over_sweep_db_re_input=float(curve.min() - info['input_mics1_8']['source_energy_db'][k]),
                                 max_over_sweep_db_re_input=float(curve.max() - info['input_mics1_8']['source_energy_db'][k])))
            info['sweep_summary'] = summ
        res['recordings'][recname] = info
        print(recname, json.dumps({k: v.get('output_minus_input_db') for k, v in info['targets'].items()},
                                  default=float), flush=True)
    res['environment'] = environment(torch)
    res['finished'] = now()
    write_json(OUT / 'locata-analysis.json', res)


# ----------------------------------------------------------------------------------------------------------------
# record
# ----------------------------------------------------------------------------------------------------------------

def cmd_record(args):
    import numpy as np
    import soundfile as sf
    load_ = lambda n: json.loads((OUT / n).read_text()) if (OUT / n).exists() else None
    rec = dict(
        label='SPATEX RESEARCH PATH: functional checks of the released spatex_variable (85.pt); no paper claim, '
              'no repeat of the official-generator evaluation (Track B VERIFIED: evidence/inputs/spatex-trackb-20261130.json)',
        registration='PROTOCOL.md "Registered 2026-11-30 22:15 KST: PHASE 4", item 3 (commit 45328c10d)',
        official_tree=dict(path=str(TREE), commit=COMMIT, state=tree_state()),
        checkpoint=dict(file='checkpoints/spatex_variable.pt', sha256=sha256(CKPT)),
        config=dict(file='configs/spatex_variable.json', sha256=sha256(CONFIG)),
        runner=dict(file='recipes/spatex_research_20261130.py', sha256=sha256(Path(__file__))),
        environments=dict(cpu='env/spatex (pinned, torch 2.4.1+cpu, 2 threads, nice 10)',
                          gpu='env/spatex-gpu (torch 2.8.0+cu128, disclosed hardware-forced deviation)'),
        interface=load_('interface.json'), mics=load_('mics.json'), speed_gpu=load_('speed-gpu.json'),
        speed_cpu=load_('speed-cpu.json'), gpu_session=load_('gpu-session.json'),
        locata_run_cpu=load_('locata-run-cpu.json'), locata_run_gpu=load_('locata-run-gpu.json'),
        locata_analysis=load_('locata-analysis.json'), rotation_synthetic=load_('rotation-synthetic.json'))
    rep_path = OUT / 'mics-gpu-replicate.npz'
    if rep_path.exists():
        rep = np.load(rep_path)
        cmp = {}
        for key in rep.files:
            sub, stem = key.split('/')
            y, _ = sf.read(str(OUT / 'mics' / sub / f'{stem}.wav'), dtype='float32', always_2d=True)
            g = rep[key]
            cmp[key] = dict(rel_max_diff=float(np.abs(g - y.T).max() / np.abs(y).max()),
                            snr_db=float(10 * np.log10((y.T.astype(np.float64) ** 2).sum()
                                                       / ((g - y.T).astype(np.float64) ** 2).sum())))
        rec['mics_gpu_vs_cpu'] = cmp
    # NaN / Inf / clipping counts on every stored output (mic-count WAVs, CLI output, every LOCATA array)
    counts = {}
    for wav in sorted((OUT / 'mics').glob('*/*.wav')) + [OUT / 'interface' / 'cli_output.wav']:
        y, _ = sf.read(str(wav), dtype='float32', always_2d=True)
        counts[str(wav.relative_to(OUT))] = bad_counts(y)
    for npz in sorted((OUT / 'locata').glob('*/*.npz')):
        with np.load(npz) as z:
            for key in z.files:
                counts[f'{npz.relative_to(OUT)}:{key}'] = bad_counts(z[key])
    if rep_path.exists():
        with np.load(rep_path) as z:
            for key in z.files:
                counts[f'mics-gpu-replicate.npz:{key}'] = bad_counts(z[key])
    rec['output_bad_sample_counts'] = dict(
        files=counts, total_nan=sum(c['nan'] for c in counts.values()), total_inf=sum(c['inf'] for c in counts.values()),
        total_clipped_abs_ge_1=sum(c['clipped_abs_ge_1'] for c in counts.values()),
        arrays_with_clipping=sorted(k for k, c in counts.items() if c['clipped_abs_ge_1']))
    rec['summary'] = args.summary_json and json.loads(Path(args.summary_json).read_text())
    rec['written'] = now()
    write_json(EVIDENCE, rec)
    print('wrote', EVIDENCE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('interface')
    sp.add_parser('mics')
    p = sp.add_parser('locata-run')
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--parts', default='primary,max_mics')
    p = sp.add_parser('speed')
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--reps', type=int, default=3)
    sp.add_parser('gpu-all')
    sp.add_parser('rotation-synthetic')
    sp.add_parser('locata-analyze')
    p = sp.add_parser('record')
    p.add_argument('--summary-json', default=None)
    args = ap.parse_args()
    dict(interface=cmd_interface, mics=cmd_mics, speed=cmd_speed, **{'locata-run': cmd_locata_run,
         'gpu-all': cmd_gpu_all, 'locata-analyze': cmd_locata_analyze, 'record': cmd_record,
         'rotation-synthetic': cmd_rotation_synthetic})[args.cmd](args)


if __name__ == '__main__':
    main()
