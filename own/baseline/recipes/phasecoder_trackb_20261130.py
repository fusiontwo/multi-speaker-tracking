"""PhaseCoder Track B, "OFFICIAL ENCODER - INDEPENDENT EVALUATION" on public LOCATA (never a Strict PASS).

Implements the PROTOCOL.md block "Registered 2026-11-30 11:38 KST: PhaseCoder Track B" (commit 039c0dcf5):
the released 6M encoder (pristine git-archive export of google-deepmind/phasecoder 7db2e47c, unmodified
checkpoint_utils.load_model / eval_step / utils.get_mag_phase_features / arbitrary_mic_geometry_embeddings,
the colab's argmax and grid) on every public LOCATA Task 1 and Task 2 recording, array benchmark2 (NAO), mics 1-8.

Subcommands (each takes --env, the virtual environment to run in; the script re-executes itself there with -I):
  prepare  verify the export file by file against the commit's blobs; regenerate _METADATA by an unmodified Orbax
           save of the randomly initialised model; build (label A) or verify (label B) checkpoint-v1-with-metadata
  infer    load the checkpoint copy with the unmodified loader; run eval_step on every 250 ms frame (batch 1, as the
           colab); write per-recording posteriors, decoded azimuths, truths and VAD fractions (npz + csv)
  score    registration items 4-6 from the stored per-frame outputs of one label
  compare  A/B bit equality of posteriors, reference arrays and metrics
  posthoc  (added after the registered results were known) re-decoding of the stored posteriors on the signed
           -180..+180 grid; a labelled diagnostic, never part of the registered metrics
  check-truth  model-independent GCC-PHAT check of truth, geometry and channel order
  record   evidence/inputs/phasecoder-trackb-20261130.json
The registered results (prepare, infer, score, compare) were produced by the runner version saved as
outputs/phasecoder-trackb-20261130/runner-as-used-for-registered-run.py (SHA-256 in each command receipt);
later edits only added posthoc, check-truth and the record fields.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True   # keep the pristine export free of __pycache__

PKG = Path(__file__).resolve().parents[1]
ART = (PKG / '.artifacts').resolve()
COMMIT = '7db2e47c4653041d5a526236f6f61e44debf3efa'
REPO = ART / 'src/phasecoder'                      # read only (git ls-tree / rev-parse); working tree NOT used
PRISTINE = ART / 'src/phasecoder-pristine-7db2e47c'
OUT = ART / 'outputs/phasecoder-trackb-20261130'
CKPT = OUT / 'checkpoint-v1-with-metadata'
DATA = ART / 'data/locata'
EQUIV = PKG / 'evidence/inputs/phasecoder-official-loader-equivalence.json'
EVIDENCE = PKG / 'evidence/inputs/phasecoder-trackb-20261130.json'
METADATA_SHA256 = '83eba75018a21886589eb8293e51337ae1b030185019e21ed45fb242f62caa8e'
MODEL_SHA256 = '77ea50be4e6d3ec5f13fb7445bf65dadbc953aa4af529f513bb04ff2efeae125'
LOADER_SHA256 = '27a6956bb0b6e2896df81e8bd037a642f81457dbc688029f8bd9a6b12a83dbfb'
COLAB_SHA256 = '9f41aacfb04889c63b402b656bf1df2f68857c4a735c783b4de1ccfdd721ba22'

FS_IN, FS_MODEL = 48000, 16000
FRAME = 4000                    # 250 ms at 16 kHz (registration item 3)
CONTEXT = 4352                  # (33 - 1) * 128 + 256, the colab's samples per inference
PAD = (CONTEXT - FRAME) // 2    # 176 samples on each side
DOWN = FS_IN // FS_MODEL        # 3
GATE_DEG = 30.0                 # measures.m: az_thresh = deg2rad(30); invalid if dist > az_thresh
TASKS = ('task1', 'task2')
# Registration item 4: a source is active in a frame if at least 50 % of its 48 kHz samples are VAD-active
# (primary); the variants use any active sample (> 0 %) and all samples active (100 %).
RULES = ('ge50', 'any', 'all')
GRIDS = ('colab', 'appendix10')
# Added after the registered results were known (see POSTHOC_NOTE); never part of the registered metrics.
POSTHOC_GRID = 'appendix10_signed_posthoc'
POSTHOC_NOTE = (
    'POST-HOC DIAGNOSTIC, not registered and not adopted: written after the registered metrics (colab grid MAE about '
    '155 deg) were known. Grid g_j = -180 + 10 j (Appendix A eq. 11 with v_min = -180, v_max = 180), i.e. the '
    'signed atan2 label range of eq. 7, which is how PROTOCOL.md (section before the registrations, "PhaseCoder v2 '
    'Appendix B gives the signed atan2(y, x) label and an endpoint-inclusive grid ... a candidate grid of -180 to '
    '+180 in 10 degree steps") reads the paper, and the "appendix_signed" grid of the 2026-11-26 synthetic '
    'direction control (.artifacts/outputs/phase-directions-geometry, run with the earlier patched loader). It is '
    'the colab mapping rotated by about 180 deg (class j: colab 9.73 j, signed 10 j - 180). Re-decoding of the '
    'stored posteriors only; no new inference. Adopting it needs a user-registered amendment in PROTOCOL.md.')
PAPER_TABLE1_LOCATA_6M = dict(MAE_deg=7.44, Acc10_percent=86.96, note='PhaseCoder Table 1, context only; '
                              'different, unpublished protocol (14 recordings, speech-frame rule, decoding)')

INTERPRETATIONS = [
    'Decoding (item 5): "argmax over the direction classes" = argmax over the 37 direction classes (indices 0-36), '
    'so every scored frame receives a direction; the no-source rate is the fraction of frames whose argmax over all '
    '38 classes is index 37 (the colab decodes argmax over all 38 and prints "No source detected" for 37).',
    'Appendix-A 10 degree grid (item 5 secondary): g_j = v_min + j (v_max - v_min)/(M - 1) with M = 37, v_min = 0, '
    'v_max = 360, i.e. class j -> 10 j degrees (class 36 -> 360 = 0). The registration fixes the spacing only; '
    'v_min = 0 follows the colab origin and the paper\'s "0 to 360 degrees" / "0-350 at 10 degree resolution".',
    'Frame variants (item 4): "any active" = at least one VAD-active sample of a source in the frame, '
    '"all active" = every sample of the frame active for that source; in every variant a frame is scored if at '
    'least one source is active under that rule, and the same rule defines the active sources used by the metrics.',
    'Frames: frame k covers 16 kHz samples [4000k, 4000k + 4000) = 48 kHz samples [12000k, 12000k + 12000); only '
    'complete frames are used (the trailing partial frame is dropped); the model input is x16[4000k - 176, '
    '4000k + 4176) with zeros outside the recording.',
    'Resampling: scipy.signal.resample_poly(x, 1, 3, axis=0) on the float64 WAV samples of channels 1-8 (the '
    'files are IEEE float, no integer scaling arises), then cast to float32 (the colab casts its audio to '
    'float32); one inference per frame (batch 1, as the colab), features by utils.get_mag_phase_features.',
    'Truth time: the frame-centre time on the array clock (audio_array_timestamps_benchmark2.txt, mean of 48 kHz '
    'samples 12000k + 5999 and 12000k + 6000); truth from the required_time row nearest to it (all rows of all '
    '31 recordings have valid_flag = 1; Tasks 1-2 are static, the within-recording truth spread is recorded).',
    'Geometry: local microphone coordinates R^T (mic_i - p) from position_array_benchmark2.txt (R = rotation_ij, '
    'p = array x, y, z, the get_truth.m transformation); they are rigid over rows (checked), and the mean over rows '
    'is used for the embeddings; truth = atan2(y_s - c_y, x_s - c_x) of the source in the same local frame, c = '
    'centroid of local microphones 1-8 of the nearest row.',
    'Primary metric when several sources are active: circular error to the nearest active source (item 6).',
]
DISCLOSURES = [
    'Before the runner existed, one read-only `git -C .artifacts/src/phasecoder status --short` was run; .git/index '
    'is unchanged (mtime 2026-11-28 12:46 KST), only the .git directory mtime moved (transient index.lock). No file '
    'of that working tree, the released checkpoint, the data or any earlier output was modified.',
    'Two pre-run smoke tests imported phasecoder_jax from the pristine export and wrote phasecoder_jax/__pycache__ '
    'into it; the first prepare run failed the export verification on those 5 .pyc files, they were deleted, and '
    'the runner was changed to never write bytecode (-B, sys.dont_write_bytecode); the verification that counts '
    '(27/27 files equal to the commit blobs, no extra file) was run afterwards, in A and in B.',
    'The scratch smoke test that regenerated _METADATA (same procedure as prepare) wrote only to the session '
    'scratchpad.',
]
SHELL_PREFIX = ('cd own/baseline && export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=6 '
                'OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 && nice -n 10 taskset -c 0-5 ')
SHELL_COMMANDS = [
    'git -C .artifacts/src/phasecoder archive 7db2e47c | tar -x -C .artifacts/src/phasecoder-pristine-7db2e47c',
] + [SHELL_PREFIX + f'.artifacts/env/{env}/bin/python -I -B recipes/phasecoder_trackb_20261130.py {sub} '
     f'--env .artifacts/env/{env} --label {label}'
     for sub, env, label in (('prepare', 'phasecoder', 'A'), ('prepare', 'phasecoder-independent', 'B'),
                             ('infer', 'phasecoder', 'A'), ('infer', 'phasecoder-independent', 'B'),
                             ('score', 'phasecoder', 'A'), ('score', 'phasecoder-independent', 'B'),
                             ('compare', 'phasecoder', 'A'), ('posthoc', 'phasecoder', 'A'),
                             ('posthoc', 'phasecoder-independent', 'B'), ('check-truth', 'phasecoder', 'A'),
                             ('record', 'phasecoder', 'A'))]
MEASURES_DEVIATIONS = [
    'Time base: measures.m evaluates at every valid optical-tracker timestamp with the 48 kHz VAD sampled to that '
    'timestamp; here it is applied once per scored 250 ms frame with the registered frame VAD rule.',
    'Aggregation: measures.m averages az_error within each VAD period of each source and measures_statistics.m '
    'averages those; here gated errors are pooled over frames (registration item 6).',
    'Kept from measures.m: the distance matrix spans all sources of the recording (also inactive ones), entries '
    'with |angdiff| > 30 degrees are set to Inf, a one-to-one minimum-cost assignment is made (munkres.m is not '
    'part of the toolkit; scipy.optimize.linear_sum_assignment on the finite entries is used, one track per frame '
    'so it reduces to the nearest source within the gate, ties to the lower source index), and an error is '
    'recorded only for an active source with an assigned track; otherwise the frame is a miss for the active sources.',
    'Reported: MAE over associated frames (LOCATA style, gated errors <= 30 deg), the association rate, and Acc@10 '
    'over all scored frames counting unassociated frames as misses (<= 10 and < 10).',
    'Azimuth frame: errors are computed in the paper convention (atan2(y, x), CCW from +x); measures.m works in '
    'LOCATA azimuth (0 = +y); a common rotation leaves |angdiff| unchanged. No elevation, OSPA, MOTA or track '
    'swap measures (one direction per frame).',
    'Not run in Octave: munkres.m and Hungarian.m are external to the official toolkit and not available offline.',
]


# ---------------------------------------------------------------- environment
def ensure_env(env):
    env = Path(env).resolve()
    if Path(sys.prefix).resolve() != env:
        python = env / 'bin/python'
        os.execve(str(python), [str(python), '-I', '-B', str(Path(__file__).resolve()), *sys.argv[1:]], dict(os.environ))
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['JAX_PLATFORMS'] = 'cpu'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def write_json(path, doc):
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=False) + '\n')


def command_receipt(name, label, extra=None):
    doc = dict(subcommand=name, label=label, python=sys.executable, prefix=sys.prefix, argv=sys.argv,
               cwd=os.getcwd(), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0),
               env={k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS', 'OMP_NUM_THREADS',
                                                   'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'XLA_FLAGS')},
               runner_sha256=sha256(Path(__file__).resolve()))
    if extra:
        doc.update(extra)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / f'command-{name}-{label}.json', doc)
    return doc


def package_versions():
    from importlib import metadata
    return {p: metadata.version(p) for p in ('jax', 'jaxlib', 'flax', 'orbax-checkpoint', 'numpy', 'scipy',
                                             'tensorstore', 'ml_dtypes')}


def import_official():
    sys.path.insert(0, str(PRISTINE))
    import phasecoder_jax
    from phasecoder_jax import checkpoint_utils, model_hparams, phasecoder_model, utils
    root = (PRISTINE / 'phasecoder_jax').resolve()
    for module in (phasecoder_jax, checkpoint_utils, model_hparams, phasecoder_model, utils):
        assert Path(module.__file__).resolve().parent == root, module.__file__
    assert sha256(phasecoder_model.__file__) == MODEL_SHA256
    assert sha256(checkpoint_utils.__file__) == LOADER_SHA256
    return checkpoint_utils, model_hparams, phasecoder_model, utils


# ---------------------------------------------------------------- prepare
def verify_export():
    listing = subprocess.run(['git', '--no-optional-locks', '-C', str(REPO), 'ls-tree', '-r', COMMIT],
                             check=True, capture_output=True, text=True).stdout.splitlines()
    rows, mismatches = [], []
    for line in listing:
        meta, path = line.split('\t', 1)
        mode, kind, blob = meta.split()
        assert kind == 'blob'
        local = PRISTINE / path
        got = git_blob_sha1(local) if local.is_file() else None
        rows.append(dict(path=path, mode=mode, blob=blob, exported_blob=got, sha256=sha256(local) if got else None))
        if got != blob:
            mismatches.append(path)
    exported = sorted(str(p.relative_to(PRISTINE)) for p in PRISTINE.rglob('*') if p.is_file())
    extra = sorted(set(exported) - {r['path'] for r in rows})
    head = subprocess.run(['git', '--no-optional-locks', '-C', str(REPO), 'rev-parse', COMMIT + '^{commit}'],
                          check=True, capture_output=True, text=True).stdout.strip()
    return dict(commit=head, export_dir=str(PRISTINE),
                export_command=f'git -C {REPO} archive {COMMIT[:8]} | tar -x -C {PRISTINE}',
                blobs_in_commit=len(rows), files_exported=len(exported), mismatches=mismatches,
                extra_files_not_in_commit=extra, all_equal=not mismatches and not extra, files=rows)


def regenerate_metadata(work):
    """An unmodified Orbax save of the randomly initialised model state (keys, types, shapes; no array values)."""
    from flax import nnx
    import orbax.checkpoint as ocp
    _, model_hparams, phasecoder_model, _ = import_official()
    model = phasecoder_model.PhasecoderModel(rngs=nnx.Rngs(params=0), hparams=model_hparams.HParams())
    _, state = nnx.split(model)
    target = work / 'save_of_random_state'
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(str(target), state)
    checkpointer.wait_until_finished()
    written = {str(p.relative_to(target)): dict(bytes=p.stat().st_size, sha256=sha256(p))
               for p in sorted(target.rglob('*')) if p.is_file()}
    return target / '_METADATA', written


def cmd_prepare(args):
    import tempfile
    receipt = command_receipt('prepare', args.label)
    export = verify_export()
    write_json(OUT / f'export-verification-{args.label}.json', export)
    assert export['all_equal'], 'pristine export differs from the commit blobs'
    released = json.loads(EQUIV.read_text())
    expected = {k.removeprefix('released checkpoints/v1/'): v for k, v in released['inputs_sha256'].items()
                if k.startswith('released checkpoints/v1/')}
    assert sorted(expected) == sorted(released['released_checkpoint_files'])
    source = PRISTINE / 'checkpoints/v1'
    present = sorted(str(p.relative_to(source)) for p in source.rglob('*') if p.is_file())
    assert present == sorted(expected), (present, sorted(expected))
    work = Path(tempfile.mkdtemp(prefix=f'metadata-{args.label}-', dir=OUT))
    try:
        metadata, written = regenerate_metadata(work)
        meta_sha = sha256(metadata)
        assert meta_sha == METADATA_SHA256, meta_sha
        if args.label == 'A':
            CKPT.mkdir(parents=False, exist_ok=False)
            for name in present:
                (CKPT / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / name, CKPT / name)
            shutil.copyfile(metadata, CKPT / '_METADATA')
        meta_bytes = metadata.stat().st_size
    finally:
        shutil.rmtree(work)
    copy = {str(p.relative_to(CKPT)): sha256(p) for p in sorted(CKPT.rglob('*')) if p.is_file()}
    checks = dict(released_files_byte_identical=all(copy.get(n) == expected[n] == sha256(source / n) for n in present),
                  only_added_file=sorted(set(copy) - set(present)) == ['_METADATA'],
                  metadata_sha256=copy.get('_METADATA'), metadata_matches_registration=copy.get('_METADATA') == METADATA_SHA256)
    doc = dict(label=args.label, packages=package_versions(), checkpoint_copy=str(CKPT),
               built_here=args.label == 'A', regenerated_metadata=dict(sha256=meta_sha, bytes=meta_bytes,
               equals_registered=meta_sha == METADATA_SHA256,
               procedure='StandardCheckpointer().save(dir, nnx.split(PhasecoderModel(rngs=nnx.Rngs(params=0), '
                         'hparams=HParams()))[1]) with the pristine export; only _METADATA is kept',
               files_written_by_the_save=written),
               copy_sha256=copy, checks=checks, receipt=receipt)
    write_json(OUT / f'checkpoint-{args.label}.json', doc)
    assert all(v for k, v in checks.items() if k != 'metadata_sha256'), checks
    print(json.dumps(checks))


# ---------------------------------------------------------------- data
def recordings():
    manifest = json.loads((DATA / 'manifest.json').read_text())
    hashes = {e['file']: e['sha256'] for e in manifest}
    dirs = sorted({str(Path(f).parent) for f in hashes if f.endswith('/benchmark2/audio_array_benchmark2.wav')},
                  key=lambda d: (d.split('/')[0], d.split('/')[1], int(d.split('/')[2].removeprefix('recording'))))
    dirs = [d for d in dirs if d.split('/')[1] in TASKS]
    return dirs, hashes


def read_table(path):
    import numpy as np
    return np.genfromtxt(path, names=True)


def time_of_day(table):
    return table['hour'] * 3600.0 + table['minute'] * 60.0 + table['second']


def wrap_to_pi(x):
    """MATLAB wrapToPi: [-pi, pi], positive odd multiples of pi map to pi."""
    import numpy as np
    y = np.mod(x + np.pi, 2 * np.pi) - np.pi
    return np.where((y == -np.pi) & (x > 0), np.pi, y)


def reference(rec, hashes, extras=None):
    """Frames, VAD fractions, geometry and truths of one recording (model independent).

    extras (check-truth only): receives the per-sample VAD and the local source positions; infer passes None.
    """
    import numpy as np
    from scipy.io import wavfile
    d = DATA / rec
    used = {}
    def check(name):
        rel = f'{rec}/{name}'
        got = sha256(d / name)
        assert got == hashes[rel], rel
        used[rel] = got
        return d / name
    sr, pcm = wavfile.read(check('audio_array_benchmark2.wav'))
    assert sr == FS_IN and pcm.ndim == 2 and pcm.shape[1] == 12 and pcm.dtype == np.float64
    n48 = pcm.shape[0]
    stamps = np.loadtxt(check('audio_array_timestamps_benchmark2.txt'), skiprows=1)
    assert stamps.shape == (n48, 6) and len(np.unique(stamps[:, :3], axis=0)) == 1
    t_audio = stamps[:, 3] * 3600 + stamps[:, 4] * 60 + stamps[:, 5]
    clock_dev = float(np.max(np.abs(t_audio - (t_audio[0] + np.arange(n48) / FS_IN))))
    req = read_table(check('required_time.txt'))
    t_req = time_of_day(req)
    assert np.all(np.diff(t_req) > 0)
    arr = read_table(check('position_array_benchmark2.txt'))
    assert np.allclose(time_of_day(arr), t_req, atol=1e-6, rtol=0)
    R = np.stack([arr[f'rotation_{i}{j}'] for i in (1, 2, 3) for j in (1, 2, 3)], axis=-1).reshape(-1, 3, 3)
    p = np.column_stack([arr[k] for k in 'xyz'])
    mics_world = np.stack([np.column_stack([arr[f'mic{i}_{k}'] for k in 'xyz']) for i in range(1, 9)], axis=1)
    mics_local = np.einsum('tji,tmj->tmi', R, mics_world - p[:, None, :])          # R^T (mic - p), per row
    finite = np.isfinite(mics_local).all(axis=(1, 2)) & np.isfinite(R).all(axis=(1, 2))
    coords = mics_local[finite].mean(axis=0)
    rigid_dev = float(np.max(np.abs(mics_local[finite] - coords)))
    assert rigid_dev < 1e-6, rigid_dev
    sources = sorted(f.name.removeprefix('position_source_').removesuffix('.txt') for f in d.glob('position_source_*.txt'))
    assert sources == sorted(f.name.removeprefix('VAD_benchmark2_').removesuffix('.txt') for f in d.glob('VAD_benchmark2_*.txt'))
    n16 = -(-n48 // DOWN)
    n = n16 // FRAME
    assert n * FRAME * DOWN <= n48
    start16 = np.arange(n) * FRAME
    start48 = start16 * DOWN
    centre = 0.5 * (t_audio[start48 + FRAME * DOWN // 2 - 1] + t_audio[start48 + FRAME * DOWN // 2])
    row = np.clip(np.searchsorted(t_req, centre), 1, len(t_req) - 1)
    row -= np.abs(centre - t_req[row - 1]) <= np.abs(t_req[row] - centre)
    assert np.all(req['valid_flag'][row] == 1)
    centroid = mics_local[row].mean(axis=1)                                            # (n, 3)
    vad, paper, locata, origin = [], [], [], []
    for name in sources:
        v = np.loadtxt(check(f'VAD_benchmark2_{name}.txt'), skiprows=1)
        assert v.shape == (n48,) and set(np.unique(v)) <= {0.0, 1.0}
        vad.append(v[:n * FRAME * DOWN].reshape(n, FRAME * DOWN).mean(axis=1))
        src = read_table(check(f'position_source_{name}.txt'))
        assert np.allclose(time_of_day(src), t_req, atol=1e-6, rtol=0)
        h = np.column_stack([src[k] for k in 'xyz'])[row]
        local = np.einsum('tji,tj->ti', R[row], h - p[row])                            # get_truth.m: v = R' (h - p)
        paper.append(np.degrees(np.arctan2(local[:, 1] - centroid[:, 1], local[:, 0] - centroid[:, 0])) % 360)
        locata.append(np.degrees(wrap_to_pi(np.arctan2(local[:, 1], local[:, 0]) - np.pi / 2)))  # mycart2sph.m
        origin.append(np.degrees(np.arctan2(local[:, 1], local[:, 0])))
        if extras is not None:
            extras.setdefault('vad_samples', []).append(v)
            extras.setdefault('source_local_m', []).append(local)
    stack = lambda xs: np.stack(xs, axis=1)
    info = dict(n48=int(n48), n16=int(n16), frames=int(n), sources=sources, clock_linearity_max_dev_s=clock_dev,
                audio_start_minus_first_required_time_s=float(t_audio[0] - t_req[0]),
                max_centre_to_tracker_row_s=float(np.max(np.abs(centre - t_req[row]))),
                rigid_geometry_max_dev_m=rigid_dev, tracker_rows=int(len(t_req)),
                invalid_tracker_rows=int(np.sum(req['valid_flag'] != 1)))
    ref = dict(start16=start16, start48=start48, centre_time_of_day_s=centre, tracker_row=row,
               vad_fraction=stack(vad), truth_paper_deg=stack(paper), truth_locata_deg=stack(locata),
               truth_origin_atan2_deg=stack(origin), mic_coordinates_m=coords)
    return pcm[:, :8], ref, info, used


def model_inputs(pcm8, n):
    import numpy as np
    from scipy.signal import resample_poly
    x16 = resample_poly(pcm8, 1, DOWN, axis=0).astype(np.float32)
    padded = np.zeros((len(x16) + 2 * CONTEXT, x16.shape[1]), dtype=np.float32)
    padded[CONTEXT:CONTEXT + len(x16)] = x16
    for k in range(n):
        lo = CONTEXT + k * FRAME - PAD
        yield padded[lo:lo + CONTEXT][np.newaxis]                                    # (1, 4352, 8)


# ---------------------------------------------------------------- infer
def state_fingerprint(model):
    import jax
    import numpy as np
    from flax import nnx
    _, state = nnx.split(model)
    rows = []
    for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]:
        a = np.asarray(leaf)
        rows.append(dict(name=jax.tree_util.keystr(path), dtype=str(a.dtype), shape=list(a.shape),
                         sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()))
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return rows, digest


def cmd_infer(args):
    import numpy as np
    receipt = command_receipt('infer', args.label)
    checkpoint_utils, model_hparams, phasecoder_model, utils = import_official()
    import jax
    import jax.numpy as jnp
    from flax import nnx
    assert jax.default_backend() == 'cpu' and all(d.platform == 'cpu' for d in jax.devices())
    target = OUT / args.label
    target.mkdir(parents=False, exist_ok=False)
    copy = json.loads((OUT / 'checkpoint-A.json').read_text())['copy_sha256']
    assert {str(p.relative_to(CKPT)): sha256(p) for p in sorted(CKPT.rglob('*')) if p.is_file()} == copy
    hparams = model_hparams.HParams()
    model = checkpoint_utils.load_model(checkpoint_path=CKPT, hparams=hparams)       # unmodified official loader
    rows, digest = state_fingerprint(model)
    init_rows, _ = state_fingerprint(phasecoder_model.PhasecoderModel(rngs=nnx.Rngs(params=0), hparams=hparams))
    init = {r['name']: r for r in init_rows}
    loader = dict(checkpoint=str(CKPT), tensors=len(rows), state_digest=digest,
                  values=int(sum(int(np.prod(r['shape'])) for r in rows)),
                  equal_to_random_initialisation=[r['name'] for r in rows if init[r['name']]['sha256'] == r['sha256']
                                                  and init[r['name']]['dtype'] == r['dtype']],
                  dtype_differs_from_initialisation=[r['name'] for r in rows if init[r['name']]['dtype'] != r['dtype']],
                  tensors_fingerprint=rows)
    write_json(target / 'loader-check.json', loader)
    bins = np.linspace(0, 360, hparams.num_output_azimuths - 1, endpoint=False)      # colab grid
    dirs, hashes = recordings()
    assert len(dirs) == 31, len(dirs)
    summary, inputs_used = [], {}
    feature_shape = None
    for rec in dirs:
        pcm8, ref, info, used = reference(rec, hashes)
        inputs_used.update(used)
        mic_embeddings = phasecoder_model.arbitrary_mic_geometry_embeddings(
            ref['mic_coordinates_m'], embedding_dim=hparams.transformer_embed_dim)
        post = []
        for audio in model_inputs(pcm8, info['frames']):
            mag_phase = utils.get_mag_phase_features(jnp.array(audio), hparams=hparams)
            feature_shape = list(mag_phase.shape)
            azimuth, _, _, _ = checkpoint_utils.eval_step(model, mag_phase, mic_embeddings)
            post.append(np.array(azimuth[0]))
        post = np.stack(post).astype(np.float32)
        assert post.shape == (info['frames'], hparams.num_output_azimuths)
        decoded = post[:, :-1].argmax(axis=1)
        tag = rec.replace('/benchmark2', '').replace('/', '-')
        arrays = dict(posteriors=post, argmax38=post.argmax(axis=1), decoded_idx=decoded,
                      decoded_colab_deg=bins[decoded], decoded_appendix10_deg=10.0 * decoded,
                      mic_embeddings=mic_embeddings, source_names=np.array(info['sources']), **ref)
        np.savez(target / f'{tag}.npz', **arrays)
        with open(target / f'{tag}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['recording', 'frame', 'start_sample_16k', 'start_sample_48k', 'centre_time_of_day_s',
                        'tracker_row', 'argmax38', 'p_no_source', 'decoded_idx', 'decoded_colab_deg',
                        'decoded_appendix10_deg'] +
                       [f'{s}_{c}' for s in info['sources'] for c in ('vad_fraction', 'truth_paper_deg', 'truth_locata_deg')] +
                       [f'p{j:02d}' for j in range(post.shape[1])])
            for k in range(info['frames']):
                w.writerow([rec, k, int(ref['start16'][k]), int(ref['start48'][k]), repr(float(ref['centre_time_of_day_s'][k])),
                            int(ref['tracker_row'][k]), int(arrays['argmax38'][k]), repr(float(post[k, -1])), int(decoded[k]),
                            repr(float(bins[decoded[k]])), repr(float(10.0 * decoded[k]))] +
                           [repr(float(ref[c][k, i])) for i in range(len(info['sources']))
                            for c in ('vad_fraction', 'truth_paper_deg', 'truth_locata_deg')] +
                           [repr(float(v)) for v in post[k]])
        summary.append(dict(recording=rec, tag=tag, **info, mic_coordinates_m=ref['mic_coordinates_m'].tolist(),
                            mic_embeddings_sha256=hashlib.sha256(mic_embeddings.astype('<f8').tobytes()).hexdigest(),
                            posteriors_sha256=hashlib.sha256(post.tobytes()).hexdigest(),
                            npz_sha256=sha256(target / f'{tag}.npz'), csv_sha256=sha256(target / f'{tag}.csv')))
        write_json(target / 'recordings.json', summary)
        print(rec, info['frames'], flush=True)
    write_json(target / 'run.json', dict(label=args.label, packages=package_versions(), receipt=receipt,
                                        model_file=phasecoder_model.__file__, feature_shape=feature_shape,
                                        model_input_shape=[1, CONTEXT, 8], batch=1, colab_grid_deg=bins.tolist(),
                                        frames_total=sum(r['frames'] for r in summary),
                                        manifest_sha256=sha256(DATA / 'manifest.json'), inputs_sha256=inputs_used))


# ---------------------------------------------------------------- score
def circ(a, b):
    import numpy as np
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def munkres_single(dist):
    """measures.m steps 2-3 for (num_srcs x num_trks) distances: gate > 30 deg -> Inf, one-to-one assignment."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    gated = np.where(dist > GATE_DEG, np.inf, dist)
    finite = np.isfinite(gated)
    assignment = -np.ones(dist.shape[0], dtype=int)
    if finite.any():
        big = np.where(finite, gated, 1e9)
        r, c = linear_sum_assignment(big)
        for i, j in zip(r, c):
            if finite[i, j]:
                assignment[i] = j
    if dist.shape[1] == 1:
        expect = int(np.argmin(gated[:, 0])) if finite.any() else -1
        got = int(np.flatnonzero(assignment == 0)[0]) if (assignment == 0).any() else -1
        assert got == expect or (got >= 0 and gated[got, 0] == gated[expect, 0])
    return assignment


def decoded_deg(a, grid):
    if grid == 'colab':
        return a['decoded_colab_deg']
    if grid == 'appendix10':
        return a['decoded_appendix10_deg']
    assert grid == POSTHOC_GRID
    return -180.0 + 10.0 * a['decoded_idx']


def frame_table(target, row, grids=GRIDS):
    import numpy as np
    with np.load(target / f"{row['tag']}.npz") as z:
        a = {k: z[k] for k in z.files}
    out = dict(recording=row['recording'], split=row['recording'].split('/')[0], task=row['recording'].split('/')[1],
               frames=len(a['decoded_idx']), argmax38=a['argmax38'], no_source=a['argmax38'] == 37)
    truth = a['truth_paper_deg']
    for g in grids:
        pred = decoded_deg(a, g)
        D = circ(pred[:, None], truth)
        for r in RULES:
            f = a['vad_fraction']
            active = f >= 0.5 if r == 'ge50' else (f > 0 if r == 'any' else f >= 1.0)
            scored = active.any(axis=1)
            nearest = np.where(active, D, np.inf).min(axis=1)
            m_err = np.full(len(pred), np.nan)
            for k in np.flatnonzero(scored):
                assign = munkres_single(D[k][:, None])
                src = np.flatnonzero(assign == 0)
                if len(src) and active[k, src[0]]:
                    m_err[k] = D[k, src[0]]
            out[(r, g)] = dict(scored=scored, n_active=active.sum(axis=1), nearest=np.where(scored, nearest, np.nan),
                               munkres=m_err)
    return out


def aggregate(tables, rule, grid):
    import numpy as np
    cat = lambda key: np.concatenate([t[(rule, grid)][key] for t in tables]) if tables else np.array([])
    scored = cat('scored').astype(bool)
    near = cat('nearest')[scored]
    m = cat('munkres')[scored]
    n_active = cat('n_active')[scored]
    nosrc = np.concatenate([t['no_source'] for t in tables])
    assoc = np.isfinite(m)
    pct = lambda x: float(100.0 * np.mean(x)) if len(x) else None
    mean = lambda x: float(np.mean(x)) if len(x) else None
    single = n_active == 1
    return dict(recordings=len(tables), frames=int(sum(t['frames'] for t in tables)), scored_frames=int(scored.sum()),
                primary_nearest=dict(MAE_deg=mean(near), Acc10_le_percent=pct(near <= 10), Acc10_lt_percent=pct(near < 10)),
                munkres_gate30=dict(associated_frames=int(assoc.sum()), association_rate_percent=pct(assoc),
                                    MAE_associated_deg=mean(m[assoc]),
                                    Acc10_le_percent_of_scored=pct(np.where(assoc, m, np.inf) <= 10),
                                    Acc10_lt_percent_of_scored=pct(np.where(assoc, m, np.inf) < 10)),
                no_source=dict(scored_frames_argmax_no_source=int(nosrc[scored].sum()),
                               rate_percent_of_scored=pct(nosrc[scored]), rate_percent_of_all_frames=pct(nosrc)),
                active_source_count_histogram={str(int(c)): int((n_active == c).sum()) for c in np.unique(n_active)},
                single_active_frames_descriptive=dict(frames=int(single.sum()), MAE_deg=mean(near[single]),
                                                      Acc10_le_percent=pct(near[single] <= 10)))


def cmd_score(args):
    import numpy as np
    receipt = command_receipt('score', args.label)
    target = OUT / args.label
    rows = json.loads((target / 'recordings.json').read_text())
    assert len(rows) == 31
    for row in rows:
        assert sha256(target / f"{row['tag']}.npz") == row['npz_sha256']
    tables = [frame_table(target, row) for row in rows]
    groups = {}
    for task in TASKS:
        for split in ('dev', 'eval'):
            groups[f'{task}/{split}'] = [t for t in tables if t['task'] == task and t['split'] == split]
        groups[f'{task}/dev+eval'] = [t for t in tables if t['task'] == task]
    for split in ('dev', 'eval'):
        groups[f'task1+task2/{split}'] = [t for t in tables if t['split'] == split]
    groups['task1+task2/dev+eval'] = tables
    metrics = {}
    for r in RULES:
        for g in GRIDS:
            key = f'frames_{r}__grid_{g}'
            metrics[key] = dict(groups={name: aggregate(ts, r, g) for name, ts in groups.items()},
                                per_recording={t['recording']: aggregate([t], r, g) for t in tables})
    with open(target / 'frames-scored.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['recording', 'frame', 'argmax38', 'no_source'] +
                   [f'{r}_{g}_{c}' for r in RULES for g in GRIDS for c in ('scored', 'n_active', 'nearest_err_deg', 'munkres_err_deg')])
        for t in tables:
            for k in range(t['frames']):
                cells = [t['recording'], k, int(t['argmax38'][k]), int(t['no_source'][k])]
                for r in RULES:
                    for g in GRIDS:
                        e = t[(r, g)]
                        cells += [int(e['scored'][k]), int(e['n_active'][k]),
                                  '' if np.isnan(e['nearest'][k]) else repr(float(e['nearest'][k])),
                                  '' if np.isnan(e['munkres'][k]) else repr(float(e['munkres'][k]))]
                w.writerow(cells)
    doc = dict(label=args.label, registration='PROTOCOL.md "Registered 2026-11-30 11:38 KST: PhaseCoder Track B" (039c0dcf5)',
               status='OFFICIAL ENCODER - INDEPENDENT EVALUATION; never a Strict PASS; not Table 1',
               primary=dict(frames='ge50', grid='colab', metric='primary_nearest'),
               paper_table1_context=PAPER_TABLE1_LOCATA_6M, interpretations=INTERPRETATIONS,
               measures_m_reimplementation=MEASURES_DEVIATIONS, receipt=receipt,
               frames_scored_csv_sha256=sha256(target / 'frames-scored.csv'), metrics=metrics)
    write_json(OUT / f'metrics-{args.label}.json', doc)
    p = metrics['frames_ge50__grid_colab']['groups']
    for name in groups:
        print(name, json.dumps(p[name]['primary_nearest']), json.dumps(p[name]['munkres_gate30']))


def cmd_posthoc(args):
    receipt = command_receipt('posthoc', args.label)
    target = OUT / args.label
    rows = json.loads((target / 'recordings.json').read_text())
    for row in rows:
        assert sha256(target / f"{row['tag']}.npz") == row['npz_sha256']
    tables = [frame_table(target, row, grids=(POSTHOC_GRID,)) for row in rows]
    groups = {}
    for task in TASKS:
        for split in ('dev', 'eval'):
            groups[f'{task}/{split}'] = [t for t in tables if t['task'] == task and t['split'] == split]
        groups[f'{task}/dev+eval'] = [t for t in tables if t['task'] == task]
    for split in ('dev', 'eval'):
        groups[f'task1+task2/{split}'] = [t for t in tables if t['split'] == split]
    groups['task1+task2/dev+eval'] = tables
    metrics = {f'frames_{r}__grid_{POSTHOC_GRID}': dict(groups={n: aggregate(ts, r, POSTHOC_GRID) for n, ts in groups.items()},
               per_recording={t['recording']: aggregate([t], r, POSTHOC_GRID) for t in tables}) for r in RULES}
    write_json(OUT / f'posthoc-signed-grid-{args.label}.json', dict(label=args.label, note=POSTHOC_NOTE, receipt=receipt,
                                                                    metrics=metrics))
    g = metrics[f'frames_ge50__grid_{POSTHOC_GRID}']['groups']
    for name in groups:
        print(name, json.dumps(g[name]['primary_nearest']), json.dumps(g[name]['munkres_gate30']))


def gcc_phat_lag(x, y, max_lag):
    import numpy as np
    n = 2 * len(x)
    G = np.fft.rfft(x, n=n) * np.conj(np.fft.rfft(y, n=n))
    cc = np.fft.irfft(G / (np.abs(G) + 1e-12), n=n)
    cc = np.concatenate([cc[-max_lag:], cc[:max_lag + 1]])
    k = int(np.argmax(cc))
    if 0 < k < len(cc) - 1:                                     # parabolic sub-sample refinement
        a, b, c = cc[k - 1], cc[k], cc[k + 1]
        return k - max_lag + 0.5 * (a - c) / (a - 2 * b + c)
    return float(k - max_lag)


def cmd_check_truth(args):
    """Model-independent check of truth, geometry and channel order: GCC-PHAT delays of the 28 microphone pairs
    (48 kHz, samples where exactly one source is VAD-active) against the delays predicted by the truth source
    position and by its point reflection through the microphone centroid in the horizontal plane (truth + 180 deg)."""
    import numpy as np
    receipt = command_receipt('check-truth', args.label)
    dirs, hashes = recordings()
    c, max_lag = 343.0, 30
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    out = []
    for rec in dirs:
        extras = {}
        pcm8, ref, info, _ = reference(rec, hashes, extras)
        M = ref['mic_coordinates_m']
        centroid = M.mean(axis=0)
        vads = np.stack(extras['vad_samples'], axis=1)
        for s, name in enumerate(info['sources']):
            only = (vads[:, s] == 1) & (vads.sum(axis=1) == 1)
            if only.sum() < FS_IN // 2:
                out.append(dict(recording=rec, source=name, single_active_samples=int(only.sum()), checked=False))
                continue
            x = pcm8[only]
            pos = np.median(extras['source_local_m'][s], axis=0)
            mirror = np.array([2 * centroid[0] - pos[0], 2 * centroid[1] - pos[1], pos[2]])
            arrival = lambda q: np.linalg.norm(M - q[None, :], axis=1) / c * FS_IN
            ta, tm = arrival(pos), arrival(mirror)
            meas = np.array([gcc_phat_lag(x[:, i], x[:, j], max_lag) for i, j in pairs])
            pred = np.array([ta[i] - ta[j] for i, j in pairs])
            opp = np.array([tm[i] - tm[j] for i, j in pairs])
            out.append(dict(recording=rec, source=name, single_active_samples=int(only.sum()), checked=True,
                            truth_paper_deg=float(np.median(ref['truth_paper_deg'][:, s])),
                            mean_abs_dev_truth_samples=float(np.mean(np.abs(meas - pred))),
                            mean_abs_dev_truth_plus_180_samples=float(np.mean(np.abs(meas - opp))),
                            corr_truth=float(np.corrcoef(meas, pred)[0, 1])))
    checked = [r for r in out if r['checked']]
    doc = dict(method='GCC-PHAT (parabolic sub-sample peak), 48 kHz, 28 pairs of microphones 1-8, c = 343 m/s, '
                      'samples where exactly this source is VAD-active (VAD_benchmark2), near-field prediction from '
                      'the local source position (median over frames) and local microphone coordinates',
               sources_checked=len(checked), sources_skipped=len(out) - len(checked),
               truth_closer_than_reflection=sum(r['mean_abs_dev_truth_samples'] < r['mean_abs_dev_truth_plus_180_samples'] for r in checked),
               max_mean_abs_dev_truth_samples=max(r['mean_abs_dev_truth_samples'] for r in checked),
               min_mean_abs_dev_truth_plus_180_samples=min(r['mean_abs_dev_truth_plus_180_samples'] for r in checked),
               min_corr_truth=min(r['corr_truth'] for r in checked), rows=out, receipt=receipt)
    write_json(OUT / 'truth-tdoa-check.json', doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ('rows', 'receipt')}))


# ---------------------------------------------------------------- compare / record
def cmd_compare(args):
    import numpy as np
    receipt = command_receipt('compare', args.label)
    A, B = (json.loads((OUT / l / 'recordings.json').read_text()) for l in 'AB')
    assert [r['recording'] for r in A] == [r['recording'] for r in B]
    rows = []
    for ra, rb in zip(A, B):
        with np.load(OUT / 'A' / f"{ra['tag']}.npz") as za, np.load(OUT / 'B' / f"{rb['tag']}.npz") as zb:
            keys = sorted(za.files)
            assert keys == sorted(zb.files)
            post_equal = za['posteriors'].dtype == zb['posteriors'].dtype and za['posteriors'].tobytes() == zb['posteriors'].tobytes()
            others = [k for k in keys if k != 'posteriors' and not np.array_equal(za[k], zb[k])]
            rows.append(dict(recording=ra['recording'], frames=ra['frames'], posteriors_bit_identical=bool(post_equal),
                             max_abs_diff=float(np.max(np.abs(za['posteriors'].astype(np.float64) - zb['posteriors']))),
                             same_argmax38=int(np.sum(za['argmax38'] == zb['argmax38'])),
                             other_arrays_differing=others, posteriors_sha256_A=ra['posteriors_sha256'],
                             posteriors_sha256_B=rb['posteriors_sha256']))
    la, lb = (json.loads((OUT / l / 'loader-check.json').read_text()) for l in 'AB')
    ma, mb = (json.loads((OUT / f'metrics-{l}.json').read_text())['metrics'] for l in 'AB')
    doc = dict(recordings=len(rows), frames=sum(r['frames'] for r in rows),
               posteriors_bit_identical_recordings=sum(r['posteriors_bit_identical'] for r in rows),
               all_posteriors_bit_identical=all(r['posteriors_bit_identical'] for r in rows),
               all_other_arrays_equal=all(not r['other_arrays_differing'] for r in rows),
               loader_state_digest_equal=la['state_digest'] == lb['state_digest'],
               metrics_equal=ma == mb, rows=rows, receipt=receipt)
    write_json(OUT / 'ab-equality.json', doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ('rows', 'receipt')}))


def convention_check():
    """Paper atan2(y, x) about the microphone centroid against LOCATA's own azimuth (get_truth.m / mycart2sph.m)."""
    import numpy as np
    rows = json.loads((OUT / 'A' / 'recordings.json').read_text())
    d_centroid, d_origin, per = [], [], []
    for row in rows:
        with np.load(OUT / 'A' / f"{row['tag']}.npz") as z:
            dc = (z['truth_paper_deg'] - z['truth_locata_deg']) % 360
            do = (z['truth_origin_atan2_deg'] - z['truth_locata_deg']) % 360
            spread = [float(np.max(circ(z['truth_paper_deg'][:, i], z['truth_paper_deg'][0, i])))
                      for i in range(z['truth_paper_deg'].shape[1])]
            loc = {str(s): float(z['truth_locata_deg'][0, i]) for i, s in enumerate(z['source_names'])}
            pap = {str(s): float(z['truth_paper_deg'][0, i]) for i, s in enumerate(z['source_names'])}
        d_centroid.append(dc.ravel()); d_origin.append(do.ravel())
        per.append(dict(recording=row['recording'], locata_azimuth_deg_first_frame=loc, paper_azimuth_deg_first_frame=pap,
                        paper_minus_locata_deg_mean=float(np.mean(dc)), within_recording_truth_spread_deg=max(spread)))
    dc, do = np.concatenate(d_centroid), np.concatenate(d_origin)
    return dict(
        question='Is the paper azimuth (Appendix A eq. 7: atan2(y_s - c_y, x_s - c_x), CCW from +x, centroid c) equal '
                 'to LOCATA azimuth (get_truth.m: v = R^T (h - p), mycart2sph: wrapToPi(atan2(v_y, v_x) - pi/2), '
                 '0 = +y, CCW, reference = array origin p) + 90 degrees?',
        same_reference_point_origin=dict(values=int(len(do)), max_abs_dev_from_90_deg=float(np.max(np.abs(do - 90.0)))),
        centroid_reference=dict(values=int(len(dc)), mean_deg=float(np.mean(dc)), min_deg=float(np.min(dc)),
                                max_deg=float(np.max(dc)), max_abs_dev_from_90_deg=float(np.max(np.abs(dc - 90.0)))),
        conclusion='paper = LOCATA + 90 deg exactly for the same reference point; with the paper\'s centroid '
                   'reference the offset deviates from 90 deg only by the parallax of the centroid against the '
                   'array origin (see max_abs_dev_from_90_deg).',
        per_recording=per)


def loader_cross_check():
    """The one restored tensor whose official-restore hash the 2026-11-28 equivalence record lists."""
    official = json.loads(EQUIV.read_text())['a_parameter_comparison']
    want = official['differing']['sin_embeddings.pe.value']['official']
    rows = {l: {r['name']: r for r in json.loads((OUT / l / 'loader-check.json').read_text())['tensors_fingerprint']} for l in 'AB'}
    got = {l: rows[l]["['sin_embeddings']['pe'].value"] for l in 'AB'}
    return dict(record=str(EQUIV.relative_to(PKG)), tensor='sin_embeddings.pe.value', recorded_official=want,
                restored_here=got['A'], equal_A=got['A']['sha256'] == want['sha256'] and got['A']['dtype'] == want['dtype'],
                equal_B=got['B']['sha256'] == want['sha256'] and got['B']['dtype'] == want['dtype'],
                tensors_recorded=official['official_loader_tensors'], values_recorded=official['values'],
                equal_to_init_recorded=official['official_restored_tensors_equal_to_random_initialisation'])


def cmd_record(args):
    command_receipt('record', args.label)
    load = lambda p: json.loads((OUT / p).read_text())
    metrics = {l: load(f'metrics-{l}.json') for l in 'AB'}
    run = {l: load(f'{l}/run.json') for l in 'AB'}
    def table(label, rule='ge50', grid='colab'):
        g = metrics[label]['metrics'][f'frames_{rule}__grid_{grid}']['groups']
        return {name: dict(recordings=v['recordings'], scored_frames=v['scored_frames'],
                           primary_nearest=v['primary_nearest'], munkres_gate30=v['munkres_gate30'],
                           no_source_rate_percent_of_scored=v['no_source']['rate_percent_of_scored']) for name, v in g.items()}
    commands = [load(p.name) for p in sorted(OUT.glob('command-*.json'))]
    doc = dict(
        title='PhaseCoder Track B: OFFICIAL ENCODER - INDEPENDENT EVALUATION on public LOCATA (Tasks 1-2, NAO, mics 1-8)',
        date='2026-11-30', status='Independent evaluation; never a Strict PASS or READY; not a Table 1 reproduction',
        registration=dict(file='PROTOCOL.md', block='Registered 2026-11-30 11:38 KST: PhaseCoder Track B', commit='039c0dcf5'),
        runner=dict(file='recipes/phasecoder_trackb_20261130.py', sha256=sha256(Path(__file__).resolve())),
        outputs=str(OUT),
        export=dict(load('export-verification-A.json'), files=None, b_recheck_all_equal=load('export-verification-B.json')['all_equal']),
        export_files=load('export-verification-A.json')['files'],
        checkpoint=dict(A=load('checkpoint-A.json'), B_recheck=load('checkpoint-B.json')),
        loader_check={l: {k: v for k, v in load(f'{l}/loader-check.json').items() if k != 'tensors_fingerprint'} for l in 'AB'},
        loader_cross_check_with_equivalence_record=loader_cross_check(),
        environments={l: dict(prefix=run[l]['receipt']['prefix'], packages=run[l]['packages']) for l in 'AB'},
        data=dict(root=str(DATA), manifest_sha256=run['A']['manifest_sha256'], inputs_sha256=run['A']['inputs_sha256'],
                  recordings=load('A/recordings.json'), frames_total=run['A']['frames_total']),
        model_io=dict(model_input_shape=run['A']['model_input_shape'], feature_shape=run['A']['feature_shape'],
                      batch=1, colab_grid_deg=run['A']['colab_grid_deg']),
        azimuth_convention_check=convention_check(),
        metrics_primary_table_A=table('A'),
        metrics_10deg_grid_table_A=table('A', grid='appendix10'),
        metrics_any_active_table_A=table('A', rule='any'),
        metrics_all_active_table_A=table('A', rule='all'),
        metrics_files={l: dict(file=str(OUT / f'metrics-{l}.json'), sha256=sha256(OUT / f'metrics-{l}.json')) for l in 'AB'},
        posthoc_signed_grid_diagnostic=dict(
            note=POSTHOC_NOTE, A_equals_B=load('posthoc-signed-grid-A.json')['metrics'] == load('posthoc-signed-grid-B.json')['metrics'],
            files={l: dict(file=str(OUT / f'posthoc-signed-grid-{l}.json'), sha256=sha256(OUT / f'posthoc-signed-grid-{l}.json')) for l in 'AB'},
            tables_A={r: {name: dict(scored_frames=v['scored_frames'], primary_nearest=v['primary_nearest'], munkres_gate30=v['munkres_gate30'])
                          for name, v in load('posthoc-signed-grid-A.json')['metrics'][f'frames_{r}__grid_{POSTHOC_GRID}']['groups'].items()}
                      for r in RULES}),
        truth_tdoa_check={k: v for k, v in load('truth-tdoa-check.json').items() if k != 'receipt'},
        timeline_utc=[dict(subcommand=c['subcommand'], label=c['label'], utc=c['utc'], runner_sha256=c['runner_sha256'])
                      for c in sorted(commands, key=lambda c: c['utc'])],
        timeline_note='prepare, infer, score and compare (the registered results) ran with runner '
                      + sha256(OUT / 'runner-as-used-for-registered-run.py') + ' (saved copy: '
                      + str(OUT / 'runner-as-used-for-registered-run.py') + '). After the registered metrics were '
                      'seen (colab grid MAE about 155 deg, no-source argmax on about 98 % of scored frames), PROTOCOL.md '
                      'and the 2026-11-26 synthetic direction control were read, and posthoc and check-truth were added.',
        disclosures=DISCLOSURES,
        ab_equality={k: v for k, v in load('ab-equality.json').items() if k != 'receipt'},
        paper_table1_context=PAPER_TABLE1_LOCATA_6M,
        interpretations_of_the_registration=INTERPRETATIONS,
        measures_m_reimplementation=MEASURES_DEVIATIONS,
        deviations_from_registration=args.deviation or [],
        shell_commands=SHELL_COMMANDS,
        commands=commands)
    write_json(EVIDENCE, doc)
    print(EVIDENCE, sha256(EVIDENCE))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('subcommand', choices=('prepare', 'infer', 'score', 'compare', 'posthoc', 'check-truth', 'record'))
    parser.add_argument('--env', required=True, type=Path, help='virtual environment, e.g. .artifacts/env/phasecoder')
    parser.add_argument('--label', required=True, choices=('A', 'B'))
    parser.add_argument('--deviation', action='append', help='record: a deviation from the registration')
    args = parser.parse_args()
    ensure_env(args.env)
    dict(prepare=cmd_prepare, infer=cmd_infer, score=cmd_score, compare=cmd_compare, posthoc=cmd_posthoc,
         record=cmd_record, **{'check-truth': cmd_check_truth})[args.subcommand](args)


if __name__ == '__main__':
    main()
