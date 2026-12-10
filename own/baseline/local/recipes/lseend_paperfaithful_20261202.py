"""LS-EEND paper-faithful track (PROTOCOL.md "Registered 2026-12-02 01:59 KST: LS-EEND paper-faithful configuration").

Input: AMI Mix-Headset 16 kHz -> `sox -R -t wav - -t wav - rate 8000` (hitachi-speech/EEND make_mixture.py:39) -> 8 kHz PCM16 WAV
files in a Kaldi directory (only_words segments, as before). Program: the README inference program train_dia_fintun_real.py
--test_from_folder with the released ami.ckpt (only the registered key-rename patch), max_speakers = 5 / 4 / 8. Scoring: official
metrics.py gen_ref (10 ms labels, collar 0, median 1, threshold 0.5); oracle SAD with the registered line-61 patch.

Run every subcommand with the environment's interpreter and -I -B, e.g.
  env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py prepare --split test --dest OUT/A/data-test \
      --tree .artifacts/src/lseend/LS-EEND --diagnostics
  env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py infer --data OUT/A/data-test --bound 5 \
      --run OUT/A/run-test-S5 --tree .artifacts/src/lseend/LS-EEND --overlay .artifacts/env/lseend-lightning-overlay
  env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py tree --dest OUT/B/tree
  env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py collect
"""
import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
OUT = ROOT / 'outputs/lseend-paperfaithful-20261202'
COMMIT = 'adcdde1327bc731cc4e718aa009b8d78317388e5'
PATCHES = [BASE / 'patches/lseend-real-checkpoint.patch', BASE / 'patches/lseend-oracle-sad-frames.patch']
CKPT = ROOT / 'models/lseend/ami.ckpt'
SOX = ROOT / 'tools/sox/usr/bin/sox'
SOX_LIB = ROOT / 'tools/sox/usr/lib/x86_64-linux-gnu'
SOX_COMMAND = ['-R', '-t', 'wav', '-', '-t', 'wav', '-', 'rate', '8000']      # make_mixture.py:39 (b851eec)
CONFIG = 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
PREDS = 'outputs/data/onl_allspk_version_10w_ver_204_ch_ver_88/preds'        # oln_tfm_enc_dec_spk_pit_on_the_fly.py:256-262
THREADS = {k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}
PAPER = {'test': {'raw': 20.76, 'oracle': 16.66}, 'dev': {'raw': 20.97, 'oracle': 16.74}}


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    pending = Path(str(path) + '.pending')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def sox_env():
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG') if k in os.environ}
    env['LD_LIBRARY_PATH'] = str(SOX_LIB)
    return env


def roster(split):
    dataset = ROOT / 'data' / ('ami-dev' if split == 'dev' else 'ami')
    rows = [r for r in read(dataset / 'manifest.json') if r['channel'] == 'ihm']
    names = (ROOT / 'src/ami/lists' / (split + '.meetings.txt')).read_text().split()
    assert len(rows) == len(names) == (18 if split == 'dev' else 16) and {r['session'] for r in rows} == set(names)
    return dataset, rows


def tracked_files(tree):
    return sorted(p.relative_to(tree).as_posix() for p in tree.rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts)


# ---------------------------------------------------------------- tree
def cmd_tree(args):
    """Fresh source tree = git archive of the pinned commit + the two registered patches; compared with A's tree."""
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    archive = subprocess.run(['git', '-C', str(ROOT / 'src/lseend'), 'archive', COMMIT, 'LS-EEND'],
                             check=True, capture_output=True).stdout
    subprocess.run(['tar', '-x', '-C', str(dest)], input=archive, check=True)
    for patch in PATCHES:
        subprocess.run(['patch', '-p1', '-d', str(dest), '-i', str(patch)], check=True)
    new = dest / 'LS-EEND'
    ref = ROOT / 'src/lseend/LS-EEND'
    listed = subprocess.run(['git', '-C', str(ROOT / 'src/lseend'), 'ls-tree', '-r', '-z', '--name-only', COMMIT, 'LS-EEND'],
                            check=True, capture_output=True, text=True).stdout.split('\0')
    names = sorted(n.removeprefix('LS-EEND/') for n in listed if n)
    present = sorted(q.relative_to(new).as_posix() for q in new.rglob('*') if q.is_file() and not q.name.endswith('.orig'))
    assert present == names, sorted(set(present) ^ set(names))[:10]
    differ = [n for n in names if sha(new / n) != sha(ref / n)]
    save(dest / 'tree.json', dict(commit=COMMIT, patches={p.name: sha(p) for p in PATCHES}, files=len(names),
                                  files_differing_from_A_tree=differ, archive_sha256=hashlib.sha256(archive).hexdigest(),
                                  manifest={n: sha(new / n) for n in names}))
    assert not differ, differ
    print('tree', new, len(names), 'files, equal to', ref)


# ---------------------------------------------------------------- prepare
def kaldi_rows(row, split, wav):
    """Same text as recipes/lseend_ami.py prepare (checked against the stored native runs)."""
    import soundfile as sf
    uri = row['session']
    info = sf.info(str(wav))
    assert info.channels == 1 and info.samplerate == 8000 and info.subtype == 'PCM_16'
    out = {'wav.scp': [f'{uri} {wav}'], 'reco2dur': [f'{uri} {info.frames / 8000:.8f}'], 'segments': [], 'utt2spk': []}
    ref = ROOT / 'src/ami/only_words/rttms' / split / (uri + '.rttm')
    for idx, line in enumerate(ref.read_text().splitlines()):
        fields = line.split()
        end = Decimal(fields[3]) + Decimal(fields[4])
        out['segments'].append(f'{uri}-{idx} {uri} {fields[3]} {end}')
        out['utt2spk'].append(f'{uri}-{idx} {fields[7]}')
    return out, info.frames, sha(ref)


def diagnostics(pcm, tree):
    """Scale diagnostic of PROTOCOL item 4: floored mel bins and float vs x32768 features (official stft/transform)."""
    import numpy as np
    import librosa
    sys.path.insert(0, str(tree))
    from datasets.feature import stft, transform
    x = pcm.astype(np.float64) / 32768
    Y = stft(x, 200, 80)
    mel = librosa.filters.mel(sr=8000, n_fft=2 * (Y.shape[1] - 1), n_mels=23)
    power = np.dot(np.abs(Y) ** 2, mel.T)
    floored = int(np.count_nonzero(power < 1e-10))
    a = transform(Y, 'logmel23_cummn')
    del Y, power
    b = transform(stft(x * 32768, 200, 80), 'logmel23_cummn')
    return dict(stft_frames=int(a.shape[0]), mel_bins=int(a.size), floored_mel_bins_float_scale=floored,
                max_abs_feature_difference_float_vs_int16_scale=float(np.max(np.abs(a - b))),
                differing_feature_values=int(np.count_nonzero(a != b)))


def cmd_prepare(args):
    import numpy as np
    import soundfile as sf
    dataset, rows = roster(args.split)
    if args.only:
        rows = [r for r in rows if r['session'] == args.only]
        assert len(rows) == 1
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    command = [str(SOX)] + ([c for c in SOX_COMMAND if c != '-R'] if args.clock_draw else SOX_COMMAND)
    version = subprocess.run([str(SOX), '--version'], env=sox_env(), check=True, capture_output=True, text=True).stdout.strip()
    tables = {k: [] for k in ('segments', 'utt2spk', 'wav.scp', 'reco2dur')}
    records = []
    native = ROOT / 'outputs' / ('lseend-native-' + args.split)
    upstream = ROOT / 'outputs' / ('lseend-upstream-sox-' + args.split)
    for row in rows:
        uid = row['session']
        clock = time.monotonic()
        audio = dataset / row['file']
        assert sha(audio) == row['sha256']
        wav = dest / (uid + '.wav')
        with audio.open('rb') as src, wav.open('wb') as out:
            warnings = subprocess.run(command, stdin=src, stdout=out, stderr=subprocess.PIPE, check=True,
                                      env=sox_env()).stderr.decode(errors='replace').strip()
        lines, frames, ref_sha = kaldi_rows(row, args.split, wav)
        for k, v in lines.items():
            tables[k] += v
        pcm, rate = sf.read(str(wav), dtype='int16')
        as_read, _ = sf.read(str(wav))                     # what kaldi_data.load_wav returns for a plain file
        assert rate == 8000 and as_read.dtype == np.float64 and np.array_equal(as_read, pcm.astype(np.float64) / 32768)
        record = dict(uid=uid, raw_sha256=row['sha256'], raw_frames_16k=row['frames'], wav_8k_sha256=sha(wav),
                      pcm_sha256=hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest(), frames_8k=int(frames),
                      reference_rttm_sha256=ref_sha, reader='soundfile float64 = int16/32768 (checked)',
                      peak_abs_int16=int(np.max(np.abs(pcm.astype(np.int32)))),
                      zero_samples=int(np.count_nonzero(pcm == 0)), sox_stderr=warnings.splitlines())
        receipt = upstream / (uid + '.json')
        if receipt.exists():
            x = read(receipt)
            record['x_run_2026_11_29_wav_sha256'] = x['alternate_wav_sha256']
            record['equal_to_x_run_wav'] = x['alternate_wav_sha256'] == record['wav_8k_sha256']
            if not args.clock_draw:
                assert record['equal_to_x_run_wav'], uid
        if args.diagnostics:
            record['scale_diagnostic'] = diagnostics(pcm, args.tree.resolve())
        record['seconds'] = time.monotonic() - clock
        records.append(record)
        print('prepare', args.split, uid, record['wav_8k_sha256'][:12], record.get('equal_to_x_run_wav'), flush=True)
    for name, lines in tables.items():
        (dest / name).write_text('\n'.join(lines) + '\n')
    if args.only:
        stored = {n: set((native / n).read_text().splitlines()) for n in ('segments', 'utt2spk', 'reco2dur')}
        equal = {n: set((dest / n).read_text().splitlines()) <= stored[n] for n in stored}
    else:
        equal = {n: (dest / n).read_bytes() == (native / n).read_bytes() for n in ('segments', 'utt2spk', 'reco2dur')}
    assert equal['segments'] and equal['utt2spk'], equal
    save(dest / 'prepare.json', dict(split=args.split, recordings=len(records), sox_command=command, sox_version=version,
                                     sox_binary_sha256=sha(SOX), libsox_sha256=sha(SOX_LIB / 'libsox.so.3.0.0'),
                                     clock_seeded_draw=bool(args.clock_draw), python=sys.executable,
                                     kaldi_files_equal_to_native_run=equal,
                                     kaldi_files_sha256={n: sha(dest / n) for n in tables}, records=records))


# ---------------------------------------------------------------- infer
def parse_time(path):
    text = Path(path).read_text()
    get = lambda key: re.search(re.escape(key) + r':\s*(.+)', text).group(1).strip()
    wall = get('Elapsed (wall clock) time (h:mm:ss or m:ss)')
    seconds = 0.0
    for part in wall.split(':'):
        seconds = seconds * 60 + float(part)
    return dict(max_rss_kbytes=int(get('Maximum resident set size (kbytes)')), wall_seconds=seconds,
                user_seconds=float(get('User time (seconds)')), system_seconds=float(get('System time (seconds)')),
                exit_status=int(get('Exit status')))


def score(cfg, folder, order):
    from metrics import gen_ref
    from pyannote.metrics.diarization import DiarizationErrorRate
    metric = DiarizationErrorRate(collar=0, skip_overlap=False)
    gen_ref(cfg, str(folder), metric, threshold=0.5, median=1)
    per = metric.results_
    assert [u for u, _ in per] == [f'file{i + 1}' for i in range(len(order))]
    comps = {k: float(v) for k, v in metric.accumulated_.items()}
    der = 100 * (comps['missed detection'] + comps['false alarm'] + comps['confusion']) / comps['total']
    pyannote_value = 100 * float(abs(metric))       # float32 tensors inside gen_ref; DER_percent uses the float64 components
    assert abs(der - pyannote_value) < 1e-4
    return dict(DER_percent=der, pyannote_abs_metric_percent=pyannote_value, components=comps,
                miss_percent=100 * comps['missed detection'] / comps['total'],
                false_alarm_percent=100 * comps['false alarm'] / comps['total'],
                confusion_percent=100 * comps['confusion'] / comps['total'],
                per_recording={uid: {k: float(v) for k, v in c.items()} for uid, (_, c) in zip(order, per)})


def cmd_infer(args):
    import numpy as np
    import h5py
    import hyperpyyaml
    import yaml
    import torch
    tree, data, run = args.tree.resolve(), args.data.resolve(), args.run.resolve()
    expected = read(BASE / 'locks/direct.json')['lseend/ami.ckpt']['sha256']
    assert sha(CKPT) == expected
    run.mkdir(parents=True, exist_ok=False)
    with (tree / CONFIG).open() as stream:
        cfg = hyperpyyaml.load_hyperpyyaml(stream)
    release_bound = cfg['data']['max_speakers']
    empty = run / 'empty-train'
    empty.mkdir()
    for name in ('wav.scp', 'utt2spk', 'segments', 'reco2dur'):
        (empty / name).write_text('')
    cfg['data'].update(train_data_dir=str(empty), val_data_dir=str(data), max_speakers=args.bound)
    cfg['training'].update(n_workers=0, init_ckpt=str(CKPT))
    cfg['log']['log_dir'] = str(run / 'logs/model')
    (run / 'evaluation.yaml').write_text(yaml.safe_dump(cfg))
    check = run / 'checkpoint'
    check.mkdir()
    (check / CKPT.name).symlink_to(CKPT)
    for d in ('tmp', 'mpl', 'numba'):
        (run / 'cache' / d).mkdir(parents=True)
    env = {k: os.environ[k] for k in ('HOME', 'PATH', 'LANG', 'USER', 'LOGNAME') if k in os.environ}
    env.update(THREADS, PYTHONPATH=str(args.overlay.resolve()), TMPDIR=str(run / 'cache/tmp'),
               MPLCONFIGDIR=str(run / 'cache/mpl'), NUMBA_CACHE_DIR=str(run / 'cache/numba'), CUDA_VISIBLE_DEVICES='')
    command = ['/usr/bin/time', '-v', '-o', str(run / 'time.txt'), sys.executable, '-B', str(tree / 'train_dia_fintun_real.py'),
               '--configs', str(run / 'evaluation.yaml'), '--test_from_folder', str(check)]
    save(run / 'command.json', dict(command=command, cwd=str(run), env=env))
    started = time.time()
    with (run / 'stdout.txt').open('wb') as out, (run / 'stderr.txt').open('wb') as err:
        subprocess.run(command, cwd=run, env=env, stdout=out, stderr=err, check=True)
    finished = time.time()
    timing = parse_time(run / 'time.txt')
    assert timing['exit_status'] == 0
    order = [line.split()[0] for line in (data / 'wav.scp').read_text().splitlines()]
    durations = {line.split()[0]: float(line.split()[1]) for line in (data / 'reco2dur').read_text().splitlines()}
    (run / 'h5').mkdir()
    outputs = {}
    for uid in order:
        produced = run / PREDS / (uid + '.npy')
        logits = np.load(produced, allow_pickle=False)
        assert logits.ndim == 2 and logits.shape[1] == args.bound and np.isfinite(logits).all()
        with h5py.File(run / 'h5' / (uid + '.h5'), 'w') as dest:
            dest['T_hat'] = 1 / (1 + np.exp(-logits))                    # visualize/gen_h5_output.py
        outputs[uid] = dict(preds_npy_sha256=sha(produced), h5_sha256=sha(run / 'h5' / (uid + '.h5')),
                            shape=list(logits.shape), active_frames_per_head=[int(v) for v in (logits > 0).sum(0)])
    stdout = (run / 'stdout.txt').read_text(errors='replace')
    found = re.findall(r"'test/preliminary_DER':\s*([0-9.eE+-]+)", stdout)
    sys.path.insert(0, str(tree))
    from sad_post_process import sad_post_proposs
    scored = yaml.safe_load((run / 'evaluation.yaml').read_text())
    result = score(scored, run / 'h5', order)
    oracle = run / 'oracle-sad'
    oracle.mkdir()
    sad_post_proposs(scored, str(run / 'h5'), str(oracle), threshold=0.5, median=1)
    oracle_result = score(scored, oracle, order)
    audio = sum(durations.values())
    split = read(data / 'prepare.json')['split']
    save(run / 'score.json', dict(
        split=split, max_speakers=args.bound, release_max_speakers=release_bound, recordings=len(order),
        pilot=len(order) not in (16, 18), paper=PAPER[split], raw=result, oracle_sad=oracle_result,
        abs_difference_points=dict(raw=abs(result['DER_percent'] - PAPER[split]['raw']),
                                   oracle_sad=abs(oracle_result['DER_percent'] - PAPER[split]['oracle'])),
        lightning_preliminary_DER=[float(v) for v in found], outputs=outputs,
        timing=dict(timing, audio_seconds=audio, rtf_end_to_end=timing['wall_seconds'] / audio,
                    started=started, finished=finished),
        provenance=dict(python=sys.executable, torch=torch.__version__, overlay=str(args.overlay.resolve()), tree=str(tree),
                        data=str(data), checkpoint_sha256=expected, config_sha256=sha(tree / CONFIG),
                        evaluation_yaml_sha256=sha(run / 'evaluation.yaml'), metrics_sha256=sha(tree / 'metrics.py'),
                        entry_sha256=sha(tree / 'train_dia_fintun_real.py'),
                        test_step_sha256=sha(tree / 'train/oln_tfm_enc_dec_spk_pit_on_the_fly.py'),
                        sad_sha256=sha(tree / 'sad_post_process.py'), prepare_sha256=sha(data / 'prepare.json'),
                        script_sha256=sha(Path(__file__)))))
    print('infer', split, args.bound, result['DER_percent'], oracle_result['DER_percent'], flush=True)


# ---------------------------------------------------------------- collect
def cmd_collect(args):
    import numpy as np
    summary = dict(registration='PROTOCOL.md "Registered 2026-12-02 01:59 KST: LS-EEND paper-faithful configuration"', runs={})
    for score in sorted(OUT.glob('*/run-*/score.json')) + sorted(OUT.glob('dither/*/run-*/score.json')):
        key = str(score.parent.relative_to(OUT))
        summary['runs'][key] = read(score)
    ab = {}
    for split in ('test', 'dev'):
        for bound in (5, 4, 8):
            a, b = (summary['runs'].get(f'{s}/run-{split}-S{bound}') for s in ('A', 'B'))
            if not (a and b):
                continue
            pa, pb = (read(OUT / s / f'data-{split}' / 'prepare.json') for s in ('A', 'B'))
            ab[f'{split}-S{bound}'] = dict(
                pcm_identical=[r['pcm_sha256'] for r in pa['records']] == [r['pcm_sha256'] for r in pb['records']],
                preds_identical=all(a['outputs'][u]['preds_npy_sha256'] == b['outputs'][u]['preds_npy_sha256'] for u in a['outputs']),
                h5_identical=all(a['outputs'][u]['h5_sha256'] == b['outputs'][u]['h5_sha256'] for u in a['outputs']),
                raw_components_equal=a['raw']['components'] == b['raw']['components'],
                oracle_components_equal=a['oracle_sad']['components'] == b['oracle_sad']['components'],
                DER_A=a['raw']['DER_percent'], DER_B=b['raw']['DER_percent'],
                oracle_DER_A=a['oracle_sad']['DER_percent'], oracle_DER_B=b['oracle_sad']['DER_percent'])
    summary['a_vs_b'] = ab
    x = {}
    for split in ('test', 'dev'):
        run = summary['runs'].get(f'A/run-{split}-S4')
        if not run:
            continue
        changed = total = 0
        maxdiff = 0.0
        for uid in run['outputs']:
            new = np.load(OUT / 'A' / f'run-{split}-S4' / PREDS / (uid + '.npy'))
            old = np.load(ROOT / 'outputs' / f'lseend-upstream-sox-{split}' / (uid + '.npy'))
            assert new.shape == old.shape
            changed += int(np.count_nonzero((new > 0) != (old > 0)))
            total += new.size
            maxdiff = max(maxdiff, float(np.max(np.abs(new - old))))
        xr = read(BASE / 'evidence/inputs' / f'lseend-ami-upstream-sox-{split}.json')
        x[split] = dict(x_run_DER=xr['DER_percent'][1], x_run_components=xr['scored_components'][1],
                        program_DER=run['raw']['DER_percent'], changed_decisions=changed, decisions=total,
                        max_abs_logit_difference=maxdiff,
                        note='X run = model.test wrapper, 1 thread (2026-11-29); this run = README Lightning test program')
    summary['s4_vs_x_run'] = x
    draws = {}
    for split in ('test', 'dev'):
        vals = [r['raw']['DER_percent'] for k, r in summary['runs'].items() if k.startswith('dither/') and f'run-{split}-S5' in k]
        orc = [r['oracle_sad']['DER_percent'] for k, r in summary['runs'].items() if k.startswith('dither/') and f'run-{split}-S5' in k]
        if vals:
            draws[split] = dict(raw=vals, raw_mean=float(np.mean(vals)), raw_min=min(vals), raw_max=max(vals),
                                raw_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                                oracle_sad=orc, oracle_mean=float(np.mean(orc)))
    summary['clock_seeded_draws_S5'] = draws
    save(OUT / 'summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'runs'}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('tree')
    p.add_argument('--dest', type=Path, required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--split', choices=('test', 'dev'), required=True)
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--tree', type=Path, required=True)
    p.add_argument('--clock-draw', action='store_true', help='registered diagnostic: the same SoX command without -R')
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--only', help='pilot: one recording')
    p = sub.add_parser('infer')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--bound', type=int, choices=(4, 5, 8), required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--tree', type=Path, required=True)
    p.add_argument('--overlay', type=Path, required=True)
    sub.add_parser('collect')
    args = parser.parse_args()
    {'tree': cmd_tree, 'prepare': cmd_prepare, 'infer': cmd_infer, 'collect': cmd_collect}[args.cmd](args)


if __name__ == '__main__':
    main()
