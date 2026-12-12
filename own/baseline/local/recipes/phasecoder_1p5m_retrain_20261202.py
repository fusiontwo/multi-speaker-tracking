"""PhaseCoder-1.5M "Small" - INDEPENDENT paper-based re-implementation of the training data and training (stream P15).

PROTOCOL.md "Registered 2026-12-02 ... PhaseCoder-1.5M independent retraining (P15)". This is NEVER the authors' 1.5M
checkpoint (unreleased); every output of this script is "INDEPENDENT RETRAIN (reduced scale)".

Model: the official, unmodified PhaseCoder model code (pristine 7db2e47c, SHA-256 checked through
recipes/phasecoder_trackb_20261130.py) with the paper's Small configuration (embed 256, 2 heads, FF 256, 2 blocks;
1,533,253 parameters) and the official feature function utils.get_mag_phase_features. Training needs pre-softmax logits;
forward_logits() repeats PhasecoderModel.__call__ line by line without the final softmax, and `verify6m` proves on the
released 6M checkpoint that softmax(forward_logits) equals the official forward bit for bit (CPU).

Training is a step-indexed stream. state.json commits the next data step, speech-pool schedule and both checkpoint
files after a full accumulated AdamW update. A restart replays any later work, including prefetched batches.
Speech pools rotate every validation interval. Time-only checkpoints allow resume; scheduled validations and the
terminal Stage-1 validation determine the Stage-2 starting weights. Older saved candidates retain their eligibility.

Subcommands
  verify6m   official 6M checkpoint through the training-side construction vs the existing evaluation path (CPU; GPU optional)
  rirgen     RIR ring generator (CPU, pyroomacoustics): shards of 64 rooms, deterministic per shard id; keeps a disk ring
             that follows the trainer's data step (deletes shards the trainer can no longer use)
  valbank    held-out validation rooms (own seed, never used for training)
  esc50      ESC-50 (Freesound-derived clips) -> 16 kHz int16, silence-trimmed, folds 1-4 train / fold 5 validation
  bench      GPU throughput / memory check and renderer-vs-scipy check (S lease)
  train      one training segment (<= --minutes); resumable; exit 0 = more to do, 10 = training complete
  status     print the training state
"""
import argparse
from contextlib import contextmanager
import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'recipes'))
import phasecoder_trackb_20261130 as tb      # noqa: E402  read-only reuse (pristine import + hashes, checkpoint copy)

ART = tb.ART
OUT = ART / 'outputs/phasecoder-1p5m-retrain-20261202'
RING = OUT / 'rirring'
TRAIN = OUT / 'train'
VALBANK = OUT / 'rir-val.npz'
ESC_NPZ = OUT / 'esc50-16k.npz'
ESC_ZIP = OUT / 'download-esc50/ESC-50-master.zip'
LIBRI = ART / 'data/librispeech-spatex-train/LibriSpeech'
LOCK = PKG / '.artifacts/dicow-second-gpu.lock'

FS, FRAME = 16000, 4000                 # 250 ms snippets at 16 kHz (paper Sec. 3.1; registration item 3)
LH = 28672                              # RIR cap (1.79 s) after -60 dB Schroeder truncation
NFFT = 32768                            # overlap-save: CTX + LH - 1 - NFFT < LH - 1 -> the 4000 outputs are alias-free
CTX = LH - 1 + FRAME                    # dry-speech context per snippet
ROOMS_PER_SHARD = 64
SEED_TRAIN, SEED_VAL = 20261202, 20261203
MIC_LAYOUT = 'repeat'                  # microphone-embedding layout in forward_logits (pristine release)
MAX_ORDER_CAP = 100                     # image-source order cap (peak RSS ~0.6 GB per worker; 1 source per simulation)
AZ_GRID = None                          # set in grids() (numpy import deferred)
NO_AZ, NO_EL, NO_DI = 37, 17, 12        # last class of each head = no source (README:75-77, Appendix B, verify6m)
SMALL = dict(transformer_embed_dim=256, transformer_num_heads=2, transformer_ff_dim=256, transformer_num_blocks=2)
MEDIUM = dict(transformer_embed_dim=256, transformer_num_heads=4, transformer_ff_dim=256, transformer_num_blocks=5)
LOSS_W = (1.0, 1.0, 0.5)                # azimuth, elevation, distance (paper Sec. 3.2)
P_SPEECH_DROP, P_DIST_DROP = 0.05, 0.05
SNR_DB = (-5.0, 15.0)

# Fixed by the registration (see PROTOCOL.md); the step plan is written into train/plan.json by `train --init`.
CFG = dict(
    micro_batch=128, accumulation=4,              # 4 x 128 = 512 (paper batch 512)
    peak_lr=1e-4, end_lr=1e-5, warmup=2000,       # Stage 1 (paper)
    stage1_fraction_of_horizon=670000 / 1500000,  # paper: stopped at 670k of a nominal 1.5M-step cosine
    stage2_peak_lr=1e-5, stage2_end_lr=9e-6,      # Stage 2 (paper)
    stage2_ratio=30000 / 670000,                  # paper: 30k Stage-2 steps after 670k Stage-1 steps
    stage2_warmup_ratio=2000 / 30000,
    adamw=dict(b1=0.9, b2=0.999, eps=1e-8, weight_decay=1e-4),   # optax.adamw defaults (paper silent)
    val_every=2000, ring_window=32, ring_ahead=8, pool_utterances=2500, val_per_mics=512,
    init_seed=0)


# ------------------------------------------------------------------------------------------------ small utilities
def now_kst():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(timespec='seconds')


@contextmanager
def atomic_output(path, mode):
    """Publish a closed, durable payload in the same directory (one trainer per run)."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open(mode) as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    parent = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)


def write_json(path, doc):
    with atomic_output(path, 'w') as f:
        f.write(json.dumps(doc, indent=1) + '\n')


def mem_available_kb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])


def guards(tag=''):
    """Directive guards: host MemAvailable > 10 GiB (stop at 11), disk free >= 20 GB absolute floor, own disk <= 3 GB."""
    import shutil
    mem = mem_available_kb()
    free = shutil.disk_usage('/').free
    own = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    if mem < 11 * 1024 * 1024:
        raise SystemExit(f'GUARD {tag}: MemAvailable {mem} kB < 11 GiB')
    if free < 20e9:
        raise SystemExit(f'GUARD {tag}: disk free {free / 1e9:.1f} GB < 20 GB')
    if own > 3.0e9:
        raise SystemExit(f'GUARD {tag}: stream disk {own / 1e9:.2f} GB > 3 GB')
    return dict(mem_available_kb=mem, disk_free_gb=round(free / 1e9, 2), stream_disk_gb=round(own / 1e9, 3))


def rss_mb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) // 1024


def grids():
    import numpy as np
    return np.linspace(-180.0, 180.0, 37), np.linspace(-90.0, 90.0, 17), np.linspace(0.1, 6.0, 12)


# ------------------------------------------------------------------------------------------------ room / RIR generation
def make_room(seed, *, materials_for_room=None, used_channels=8, rt60_target=None):
    """One shoebox room, one 8-microphone array (i.i.d. uniform in a ball of diameter U[7, 18] cm), two sources.

    Paper (Sec. 3.2): image-source RIRs; 3-8 microphones within a sphere of 7-18 cm diameter; source >= 0.1 m from the
    array; rooms up to 10.5 x 10.5 x 5.0 m; mean RT60 0.47 s (min 0.08, max 1.42). Ours: room sides U[3, 10.5] x U[3, 10.5]
    x U[2.5, 5.0] m; RT60 target log-uniform on [0.08, 1.42] s (mean 0.466 s); pyroomacoustics inverse-Sabine absorption
    and image order; array centre and sources uniform in the room 0.1 m from walls; source distance to the array centre
    >= 0.1 m. Training uses a random subset of 3-8 of the 8 microphones (i.i.d. points -> any subset is i.i.d. too)."""
    import numpy as np
    import pyroomacoustics as pra
    # Parallel image-source accumulation can change even the stored float16 RIR.
    pra.constants.set('num_threads', 1)
    rng = np.random.default_rng(seed)
    while True:
        rt60 = float(np.exp(rng.uniform(np.log(0.08), np.log(1.42))))
        if rt60_target is not None:
            rt60 = float(rt60_target)
        for _ in range(1000):
            dims = np.array([rng.uniform(3.0, 10.5), rng.uniform(3.0, 10.5), rng.uniform(2.5, 5.0)])
            try:
                e_abs, max_order = pra.inverse_sabine(rt60, dims)
                break
            except ValueError:
                continue
        else:
            continue
        break
    diam = float(rng.uniform(0.07, 0.18))
    rad = diam / 2
    centre = np.array([rng.uniform(0.1 + rad, dims[i] - 0.1 - rad) for i in range(3)])
    u = rng.normal(size=(8, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    mics = centre + u * (rad * rng.uniform(0.0, 1.0, size=(8, 1)) ** (1.0 / 3.0))
    srcs = []
    while len(srcs) < 2:
        s = np.array([rng.uniform(0.1, dims[i] - 0.1) for i in range(3)])
        origin = centre if materials_for_room is None else mics[:used_channels].mean(axis=0)
        if np.linalg.norm(s - origin) >= 0.1:
            srcs.append(s)
    order_used = min(int(max_order), MAX_ORDER_CAP)      # memory cap (coordinator 10:19: RSS ~ images ~ order^3)
    materials = pra.Material(e_abs) if materials_for_room is None else materials_for_room(dims, e_abs)
    rirs, cut_full = [], []
    for k in range(2):                                     # one simulation per source keeps the image list small
        room = pra.ShoeBox(dims, fs=FS, materials=materials, max_order=order_used)
        room.add_source(srcs[k])
        room.add_microphone_array(mics.T)
        room.compute_rir()
        n = max(len(room.rir[m][0]) for m in range(8))
        h = np.zeros((8, n))
        for m in range(8):
            h[m, :len(room.rir[m][0])] = room.rir[m][0]
        del room
        e = np.cumsum((h ** 2).sum(axis=0)[::-1])[::-1]
        cut = int(np.searchsorted(-e / e[0], -1e-6)) + 1          # -60 dB of the remaining (Schroeder) energy
        cut_full.append((n, cut))
        rirs.append(h[:, :min(cut, LH)].astype(np.float16))
    return dict(rirs=rirs, mics=mics, srcs=np.array(srcs), dims=dims, rt60=rt60, e_abs=float(e_abs),
                max_order=int(max_order), order_used=order_used, diam=diam, cut_full=cut_full)


def _room_job(args):
    seed_base, room_id = args
    return room_id, make_room([seed_base, room_id])


def write_shard(path, rooms, expected_sha256=None):
    import numpy as np
    flat, off, length, mics, src, room, pair, rt60, order, dims, cuts = [], [0], [], [], [], [], [], [], [], [], []
    for rid, r in rooms:
        for k in range(2):
            h = r['rirs'][k]
            flat.append(h.reshape(-1))
            off.append(off[-1] + h.size)
            length.append(h.shape[1])
            mics.append(r['mics'])
            src.append(r['srcs'][k])
            room.append(rid)
            pair.append(len(room) - 1 + (1 if k == 0 else -1))
            rt60.append(r['rt60'])
            order.append((r['max_order'], r['order_used']))
            dims.append(r['dims'])
            cuts.append(r['cut_full'][k])
    with atomic_output(path, 'w+b') as stream:
        np.savez(stream, rir=np.concatenate(flat), off=np.array(off, np.int64), length=np.array(length, np.int32),
                 mics=np.array(mics), src=np.array(src), room=np.array(room, np.int64), pair=np.array(pair, np.int32),
                 rt60=np.array(rt60), order=np.array(order, np.int32), dims=np.array(dims), cuts=np.array(cuts, np.int64))
        if expected_sha256:
            stream.seek(0)
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected_sha256:
                Path(stream.name).unlink()
                raise ValueError(f'Regenerated RIR differs from the historical shard digest: {path}')


def shard_stats(j, path):
    """Per-shard summary appended to ring-shards.jsonl before a shard can be deleted (evidence of what was trained on)."""
    import numpy as np
    z = load_shard(path)
    order = z['order'].reshape(-1, 2)
    cuts = z['cuts'].reshape(-1, 2)
    return dict(shard=j, rirs=int(len(z['length'])), rooms=int(len(np.unique(z['room']))), room_ids=[int(z['room'].min()), int(z['room'].max())],
                rt60_target=[round(float(x), 4) for x in z['rt60'][::2]], order_needed=order[::2, 0].tolist(),
                order_capped=int(np.sum(order[::2, 0] > order[::2, 1])), length_mean=float(z['length'].mean()),
                length_at_cap=int(np.sum(cuts[:, 1] > LH)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def load_shard(path):
    import numpy as np
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def shard_path(j):
    return RING / f'shard-{j:06d}.npz'


def ring_needed(data_step, sps, window):
    """Shards in use at a data step: [s - window + 1, s] with s = window - 1 + data_step // sps."""
    s = window - 1 + data_step // sps
    return s - window + 1, s


def cmd_rirgen(args):
    import fcntl
    RING.mkdir(parents=True, exist_ok=True)
    # POSIX process locks release on trainer death, including with forked workers.
    with (RING / '.writer.lock').open('a') as stream:
        fcntl.lockf(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate_ring(args)


def generate_ring(args):
    import multiprocessing as mp
    from importlib.metadata import version
    with open(OUT / 'rirgen.log', 'a') as log:
        print(f'start {now_kst()} workers={args.workers} pid={os.getpid()}', file=log, flush=True)
    stats_p = OUT / 'ring-shards.jsonl'
    with open(stats_p, 'a+') as fs:
        fs.seek(0)
        done = {}
        while True:
            offset = fs.tell()
            line = fs.readline()
            if not line:
                break
            if not line.endswith('\n'):           # interrupted append; recover from the published shard below
                fs.seek(offset)
                fs.truncate()
                break
            record = json.loads(line)
            idx, digest = record['shard'], record.get('sha256')
            if done.get(idx) and digest and done[idx] != digest:
                raise ValueError(f'Conflicting historical digests for RIR shard {idx}')
            done[idx] = digest or done.get(idx)
        for p in sorted(RING.glob('shard-*[0-9].npz')):
            k = int(p.stem.split('-')[1])
            if k not in done:
                record = shard_stats(k, p)
                fs.write(json.dumps(record) + '\n')
                done[k] = record['sha256']
            elif done[k]:
                with p.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != done[k]:
                        raise ValueError(f'Existing RIR differs from the historical shard digest: {p}')
    with open(OUT / 'rirgen.log', 'a') as log, mp.get_context('fork').Pool(args.workers, maxtasksperchild=8) as pool:
        while True:
            prog = json.loads((TRAIN / 'progress.json').read_text()) if (TRAIN / 'progress.json').exists() else {}
            if prog.get('complete'):
                print(f'training complete, stop {now_kst()}', file=log, flush=True)
                return
            plan = json.loads((TRAIN / 'plan.json').read_text()) if (TRAIN / 'plan.json').exists() else None
            sps, window = (plan['steps_per_shard'], plan['ring_window']) if plan else (10 ** 9, CFG['ring_window'])
            lo_ck, hi = ring_needed(int(prog.get('checkpoint_data_step', 0)), sps, window)
            _, hi_now = ring_needed(int(prog.get('data_step', 0)), sps, window)
            for old in sorted(RING.glob('shard-*[0-9].npz')):           # skip interrupted .tmp.npz writes
                k = int(old.stem.split('-')[1])
                if k < lo_ck - 2:
                    old.unlink()
                    print(f'deleted shard {k} {now_kst()}', file=log, flush=True)
            j = lo_ck
            while shard_path(j).exists():
                j += 1
            if j > max(hi, hi_now) + args.ahead:
                time.sleep(5)
                continue
            try:
                g = guards('rirgen')
                if mem_available_kb() < 14 * 1024 * 1024:
                    raise SystemExit(f'GUARD rirgen: MemAvailable {mem_available_kb()} kB < 14 GiB, pausing')
            except SystemExit as e:
                print(str(e), now_kst(), file=log, flush=True)
                time.sleep(60)
                continue
            t0 = time.time()
            ids = [(SEED_TRAIN, j * ROOMS_PER_SHARD + i) for i in range(ROOMS_PER_SHARD)]
            rooms = sorted(pool.imap_unordered(_room_job, ids), key=lambda r: r[0])
            write_shard(shard_path(j), rooms, done.get(j))
            if not done.get(j):
                record = dict(shard_stats(j, shard_path(j)), renderer=version('pyroomacoustics'), renderer_threads=1)
                with open(stats_p, 'a') as fs:
                    fs.write(json.dumps(record) + '\n')
                    fs.flush()
                    os.fsync(fs.fileno())
                done[j] = record['sha256']
            print(f'shard {j} {time.time() - t0:.1f}s {shard_path(j).stat().st_size / 1e6:.1f}MB {g} {now_kst()}',
                  file=log, flush=True)


def cmd_valbank(args):
    import multiprocessing as mp
    if VALBANK.exists():
        raise SystemExit(f'{VALBANK} exists')
    ids = [(SEED_VAL, i) for i in range(ROOMS_PER_SHARD)]
    with mp.get_context('fork').Pool(args.workers, maxtasksperchild=8) as pool:
        rooms = sorted(pool.imap_unordered(_room_job, ids), key=lambda r: r[0])
    write_shard(VALBANK, rooms)
    import resource
    print('wrote', VALBANK, VALBANK.stat().st_size, 'max worker RSS MB',
          resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024)


# ------------------------------------------------------------------------------------------------ ESC-50 distractors
def cmd_esc50(args):
    """ESC-50 (Piczak 2015; 2,000 five-second clips from freesound.org, 44.1 kHz) -> 16 kHz int16, leading/trailing
    digital silence trimmed (|x| < 1e-4), folds 1-4 = training distractors, fold 5 = validation distractors."""
    import csv
    import io
    import zipfile
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    zf = zipfile.ZipFile(ESC_ZIP)
    meta_name = [n for n in zf.namelist() if n.endswith('meta/esc50.csv')][0]
    rows = list(csv.DictReader(io.StringIO(zf.read(meta_name).decode())))
    root = meta_name[:-len('meta/esc50.csv')]
    clips, fold, cat, names = [], [], [], []
    for r in rows:
        x, sr = sf.read(io.BytesIO(zf.read(root + 'audio/' + r['filename'])), dtype='float64', always_2d=True)
        x = x.mean(axis=1)
        y = resample_poly(x, 160, 441)            # 44.1 kHz -> 16 kHz
        nz = np.flatnonzero(np.abs(y) >= 1e-4)
        if len(nz) == 0:
            continue
        y = y[nz[0]:nz[-1] + 1]
        clips.append(np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16))
        fold.append(int(r['fold']))
        cat.append(r['category'])
        names.append(r['filename'])
    off = np.cumsum([0] + [len(c) for c in clips])
    np.savez(ESC_NPZ, audio=np.concatenate(clips), off=off, fold=np.array(fold), category=np.array(cat),
             filename=np.array(names))
    print('clips', len(clips), 'samples', off[-1], 'bytes', ESC_NPZ.stat().st_size)


def load_esc(folds):
    import numpy as np
    with np.load(ESC_NPZ) as z:
        audio, off, fold = z['audio'], z['off'], z['fold']
    keep = [i for i in range(len(fold)) if fold[i] in folds]
    return [audio[off[i]:off[i + 1]].copy() for i in keep]      # copies: do not keep the whole array alive (RSS)


# ------------------------------------------------------------------------------------------------ speech pools
def libri_files(split):
    return sorted((LIBRI / split).rglob('*.flac'))


def load_pool(files, threads=6):
    import numpy as np
    import soundfile as sf
    from concurrent.futures import ThreadPoolExecutor

    def rd(p):
        x, sr = sf.read(str(p), dtype='int16')
        assert sr == FS and x.ndim == 1, p
        return x
    with ThreadPoolExecutor(threads) as ex:
        out = list(ex.map(rd, files))
    return [x for x in out if len(x) >= FRAME]


def train_pool_files(segment, n, seed=SEED_TRAIN):
    import numpy as np
    files = libri_files('train-clean-100')
    perm = np.random.default_rng([seed, 7]).permutation(len(files))
    start = (segment * n) % len(files)
    idx = [perm[(start + i) % len(files)] for i in range(n)]
    return [files[i] for i in idx]


def val_pool_files(n=600):
    import numpy as np
    files = libri_files('dev-clean')
    perm = np.random.default_rng([SEED_VAL, 7]).permutation(len(files))
    return [files[i] for i in sorted(perm[:n])]


# ------------------------------------------------------------------------------------------------ microphone embeddings
def mpe_batch(mics):
    """Vectorised official arbitrary_mic_geometry_embeddings (phase modulation, alpha 7, beta 4, D 256) for (B, C, 3);
    equality with the official function is asserted in check_mpe()."""
    import numpy as np
    rel = mics - mics.mean(axis=1, keepdims=True)
    r = np.sqrt((rel ** 2).sum(axis=2))
    # Equation (3) multiplies every component by r. At the centroid its
    # continuous extension is zero, independent of the undefined angle.
    cosine = np.divide(rel[..., 2], r, out=np.zeros_like(r), where=r != 0)
    theta = np.arccos(np.clip(cosine, -1, 1))
    phi = np.arctan2(rel[..., 1], rel[..., 0])
    v = (4 / 256) * np.arange(256 / 4)
    a = 2 * np.pi * 4.0 * v
    p = np.concatenate([np.cos(a + theta[..., None]), np.sin(a + theta[..., None]),
                        np.cos(a + phi[..., None]), np.sin(a + phi[..., None])], axis=-1)
    return 7.0 * r[..., None] * p


def check_mpe(phasecoder_model):
    import numpy as np
    rng = np.random.default_rng(1)
    worst = 0.0
    for C in range(3, 9):
        m = rng.normal(size=(4, C, 3)) * 0.05
        mine = mpe_batch(m)
        for b in range(4):
            off = phasecoder_model.arbitrary_mic_geometry_embeddings(m[b], embedding_dim=256)
            error = float(np.max(np.abs(off - mine[b])))
            if not np.isfinite(error):
                raise ValueError(f'Nonfinite microphone embedding difference for {C} microphones, sample {b}')
            worst = max(worst, error)
    assert worst < 1e-12, worst
    return worst


# ------------------------------------------------------------------------------------------------ batch assembly (host)
class Window:
    """RIR shards in use (training ring window or the validation bank)."""

    def __init__(self):
        self.shards = {}

    def set(self, ids, wait=True, log=None):
        for k in list(self.shards):
            if k not in ids:
                del self.shards[k]
        waited = 0.0
        for k in ids:
            if k in self.shards:
                continue
            p = shard_path(k)
            t0 = time.time()
            while wait and not p.exists():
                time.sleep(2)
            waited += time.time() - t0
            self.shards[k] = load_shard(p)
        self.keys = sorted(self.shards)
        self.counts = [len(self.shards[k]['length']) for k in self.keys]
        return waited


def target_reaches_frame(speech, filters):
    """Does any nonzero dry sample reach the supervised frame via a nonzero RIR tap?"""
    import numpy as np
    start = LH - 1
    stop = start + FRAME
    lag = filters.shape[1] // 2
    if filters.shape[1] and np.any(filters[:, lag]) and np.any(speech[start - lag:stop - lag]):
        return True
    taps = np.flatnonzero(np.any(filters != 0, axis=0))
    # Each tap can receive dry samples from [start - tap, stop - tap).
    occupied = np.empty(speech.size + 1, dtype=np.int32)
    occupied[0] = 0
    np.cumsum(speech != 0, dtype=np.int32, out=occupied[1:])
    return bool(np.any(occupied[stop - taps] != occupied[start - taps]))


def source_targets(offset):
    """Appendix B angles and distance relative to the selected microphone centroid."""
    import numpy as np
    az_g, el_g, di_g = grids()
    az = np.degrees(np.arctan2(offset[:, 1], offset[:, 0]))
    el = np.degrees(np.arctan2(offset[:, 2], np.hypot(offset[:, 0], offset[:, 1])))
    di = np.linalg.norm(offset, axis=1)
    lab = np.stack([np.abs(az_g[None] - az[:, None]).argmin(1), np.abs(el_g[None] - el[:, None]).argmin(1),
                    np.abs(di_g[None] - di[:, None]).argmin(1)], axis=1).astype(np.int32)
    truth = np.stack([az, el, di], axis=1)
    return lab, truth


def assemble(rng, C, B, win, pool, esc=None, *, label_empty_context=False, label_rir_support=False, source_metadata=False, room_metadata=False, provenance=False, fixed_layout=False, aligned_contexts=False, entry_ids=None):
    """Host side of one micro-batch: dry speech contexts, RIR subsets, embeddings, labels (+ distractor inputs).
    All random draws are vectorised from `rng`; the per-example loop only copies arrays."""
    import numpy as np
    cum = np.cumsum([0] + list(win.counts))
    flat = rng.integers(cum[-1], size=B) if entry_ids is None else np.asarray(entry_ids)
    if flat.shape != (B,) or np.any(flat < 0) or np.any(flat >= cum[-1]):
        raise ValueError('Invalid flat RIR indices')
    si = np.searchsorted(cum, flat, side='right') - 1
    ei = flat - cum[si]
    sel = np.argsort(rng.random((B, 8)), axis=1)[:, :C]                 # random subset and channel order
    ang = rng.uniform(-np.pi, np.pi, size=B)                             # frame rotation about z
    mirror = rng.random(B) < 0.5                                         # frame mirror y -> -y
    ui = rng.integers(len(pool), size=B)
    uo = rng.random(B)
    if fixed_layout:
        sel = np.broadcast_to(np.arange(C), (B, C))
        ang = np.zeros(B)
        mirror = np.zeros(B, dtype=bool)
    if aligned_contexts:
        if len(pool) != B or any(len(x) != CTX for x in pool):
            raise ValueError('Expected one complete causal context per example')
        ui = np.arange(B)
    drop = rng.random(B) < P_SPEECH_DROP                                 # 5 % speech dropout -> no-source labels
    spc = np.zeros((B, CTX), np.float32)
    rir = np.zeros((B, C, LH), np.float16)
    m = np.zeros((B, C, 3))
    src = np.zeros((B, 3))
    if esc is not None:
        snr = rng.uniform(*SNR_DB, size=B).astype(np.float32)
        keep_d = (rng.random(B) >= P_DIST_DROP).astype(np.float32)
        di_idx = rng.integers(len(esc), size=B)
        do = rng.random(B)
        dsp = np.zeros((B, CTX), np.float32)
        drir = np.zeros((B, C, LH), np.float16)
        if source_metadata:
            distractor_xyz = np.empty((B, 3))
    for b in range(B):
        sh = win.shards[win.keys[si[b]]]
        e = int(ei[b])
        L = int(sh['length'][e])
        rir[b, :, :L] = sh['rir'][sh['off'][e]:sh['off'][e + 1]].reshape(8, L)[sel[b]]
        m[b] = sh['mics'][e][sel[b]]
        src[b] = sh['src'][e]
        u = pool[ui[b]]
        o = LH - 1 if aligned_contexts else int(uo[b] * (len(u) - FRAME + 1))
        seg = u[max(0, o - LH + 1):o + FRAME]
        spc[b, CTX - len(seg):] = seg
        if label_rir_support and not drop[b]:
            drop[b] = not target_reaches_frame(spc[b], rir[b, :, :L])
        if esc is not None:
            q = int(sh['pair'][e])
            if source_metadata:
                distractor_xyz[b] = sh['src'][q]
            Lq = int(sh['length'][q])
            drir[b, :, :Lq] = sh['rir'][sh['off'][q]:sh['off'][q + 1]].reshape(8, Lq)[sel[b]]
            d = esc[di_idx[b]]
            od = int(do[b] * max(1, len(d) - FRAME + 1))
            seg = d[max(0, od - LH + 1):od + FRAME]
            dsp[b, CTX - len(seg):] = seg
    spc *= np.float32(1.0 / 32768.0)
    # exact coordinate-frame augmentation applied to microphones and source (relative to the centroid of the used mics)
    c, s_ = np.cos(ang), np.sin(ang)
    R = np.zeros((B, 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s_, s_, c, 1.0
    R[mirror, 1, :] *= -1.0
    cen = m.mean(axis=1, keepdims=True)
    mt = np.einsum('bij,bcj->bci', R, m - cen)
    st = np.einsum('bij,bj->bi', R, src - cen[:, 0])
    lab, truth = source_targets(st)
    if label_empty_context and not label_rir_support:
        # An all-zero causal speech context contributes zero at every microphone,
        # including the reverberation tail. Leave quiet or partially voiced contexts intact.
        drop |= ~np.any(spc, axis=1)
    lab[drop] = (NO_AZ, NO_EL, NO_DI)
    truth[drop] = np.nan
    keep_s = (~drop).astype(np.float32)
    out = dict(spc=spc, rir=rir, mpe=mpe_batch(mt).astype(np.float32), lab=lab, keep_s=keep_s, truth=truth, mics=mt)
    if room_metadata:
        out["room_id"] = np.array([win.shards[win.keys[j]]["room"][i] for j, i in zip(si, ei)], dtype=np.int64)
    if source_metadata:
        out["source_xyz"] = st
        out["channel_indices"] = sel
        if esc is not None:
            out["distractor_xyz"] = np.einsum("bij,bj->bi", R, distractor_xyz - cen[:, 0])
    if provenance:
        out['shard_index'] = np.asarray(win.keys)[si]
        out['entry_index'] = ei
        out['speech_index'] = ui
        out['crop_start'] = (np.full(B, LH - 1) if aligned_contexts else
                             np.array([int(v * (len(pool[j]) - FRAME + 1)) for j, v in zip(ui, uo)]))
        if esc is not None:
            out['noise_index'] = di_idx
            out['noise_crop_start'] = np.array([int(v * max(1, len(esc[j]) - FRAME + 1)) for j, v in zip(di_idx, do)])
    if esc is not None:
        dsp *= np.float32(1.0 / 32768.0)
        out.update(dsp=dsp, drir=drir, snr=snr, keep_d=keep_d)
    return out


# ------------------------------------------------------------------------------------------------ JAX side
def import_official():
    checkpoint_utils, model_hparams, phasecoder_model, utils = tb.import_official()   # pristine, SHA-256 asserted
    return checkpoint_utils, model_hparams, phasecoder_model, utils


def build(hp_overrides, seed=0):
    from flax import nnx
    checkpoint_utils, model_hparams, phasecoder_model, utils = import_official()
    hp = dataclasses.replace(model_hparams.HParams(), **hp_overrides)
    model = phasecoder_model.PhasecoderModel(rngs=nnx.Rngs(params=seed), hparams=hp)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    return hp, graphdef, params, rest, utils


def forward_logits(model, x, mic_positional_embedding, *, stages=None, spatial_token=None, layout=None, sequential=True):
    """PhasecoderModel.__call__ (PRISTINE official 7db2e47c export, not the edited working tree) line by line, returning the three pre-softmax logits + embedding."""
    import jax.numpy as jnp
    from flax import nnx
    batch_size = x.shape[0]
    num_mics = x.shape[3] // 2
    num_frames = x.shape[1]
    mic_positional_embedding = mic_positional_embedding[:, :num_mics, :]
    if stages is not None:
        stages['geometry'] = mic_positional_embedding.mean(1)
    binding = MIC_LAYOUT if layout is None else layout
    if binding == 'repeat':           # pristine 7db2e47c phasecoder_model.py:225-226 (v1 training and every evaluation)
        mic_positional_embedding = jnp.repeat(mic_positional_embedding, num_frames, axis=1)
    elif binding == 'tile':           # patch p = f*C + c gets mic c (gates diagnostics, 2026-12-02 18:5x)
        mic_positional_embedding = jnp.tile(mic_positional_embedding, (1, num_frames, 1))
    else:
        raise ValueError(binding)
    mags, phases = jnp.split(x, 2, axis=3)
    x = jnp.concatenate([mags, phases], axis=2)
    x = jnp.transpose(x, (0, 1, 3, 2))
    x = jnp.reshape(x, (batch_size, num_frames * num_mics, -1))
    x = model.proj_layer(x)
    cls_tokens_broadcasted = jnp.broadcast_to(model.cls_tokens.value, (batch_size, model.num_cls_tokens, model.embedding_dim))
    x = jnp.concatenate([cls_tokens_broadcasted, x], axis=1)
    x = x.at[:, model.num_cls_tokens:, :].add(mic_positional_embedding)
    x = model.sin_embedding_layer_frames(x, num_mics, num_frames * num_mics + model.num_cls_tokens)
    if sequential:
        x = model.sin_embeddings(x)
    if spatial_token is not None:
        # Optional research arm. The native public trace uses the unmodified CLS token.
        x = x.at[:, 0, :spatial_token.shape[1]].add(spatial_token)
    if stages is not None:
        stages['pre_attention'] = x[:, model.num_cls_tokens:].mean(1)
    for index, block in enumerate(model.transformer_block_list):
        if stages is not None:
            stages[f'attention{index}'] = block.attention(x)[:, 0]
        x = block(x)
        if stages is not None:
            stages[f'block{index}'] = x[:, 0]
    x = model.dense_1(x[:, 0])
    x = nnx.relu(x)
    x = model.dense_2(x)
    x = nnx.relu(x)
    return model.dense_azimuth(x), model.dense_dist(x), model.dense_elevation(x), x


def make_fns(graphdef, rest, hp, utils, loss_w=None):
    lw = LOSS_W if loss_w is None else tuple(loss_w)      # default = registered 1 / 1 / 0.5
    import jax
    import jax.numpy as jnp
    from flax import nnx

    def render(spc, rir):
        S = jnp.fft.rfft(spc, NFFT)
        H = jnp.fft.rfft(rir.astype(jnp.float32), NFFT)
        y = jnp.fft.irfft(S[:, None, :] * H, NFFT)[:, :, LH - 1:LH - 1 + FRAME]
        return jnp.transpose(y, (0, 2, 1))                             # (B, 4000, C)

    def mix(batch):
        y = render(batch['spc'], batch['rir'])
        if 'dsp' in batch:
            d = render(batch['dsp'], batch['drir'])
            ps = jnp.mean(y ** 2, axis=(1, 2))
            pd = jnp.mean(d ** 2, axis=(1, 2))
            g = jnp.where(pd > 1e-12, jnp.sqrt(ps / jnp.maximum(pd, 1e-12) / 10.0 ** (batch['snr'] / 10.0)), 0.0)
            return y * batch['keep_s'][:, None, None] + d * (g * batch['keep_d'])[:, None, None]
        return y * batch['keep_s'][:, None, None]

    def losses_x(params, x, mpe, lab):
        model = nnx.merge(graphdef, params, rest)
        az, di, el, _ = forward_logits(model, x, mpe)
        ce = lambda lg, t: -jnp.take_along_axis(jax.nn.log_softmax(lg), t[:, None], axis=1)[:, 0]
        la, le, ld = ce(az, lab[:, 0]), ce(el, lab[:, 1]), ce(di, lab[:, 2])
        tot = lw[0] * la + lw[1] * le + lw[2] * ld
        return jnp.mean(tot), (la, le, ld, az, el, di)

    def losses(params, batch):
        x = utils.get_mag_phase_features(mix(batch), hparams=hp)
        return losses_x(params, x, batch['mpe'], batch['lab'])

    @jax.jit
    def grad_step(params, batch):
        (loss, aux), g = jax.value_and_grad(losses, has_aux=True)(params, batch)
        return loss, g

    @jax.jit
    def eval_wave(params, wave, mpe, lab):
        x = utils.get_mag_phase_features(wave, hparams=hp)
        loss, (la, le, ld, az, el, di) = losses_x(params, x, mpe, lab)
        return la, le, ld, jnp.argmax(az, 1), jnp.argmax(az[:, :NO_AZ], 1), jnp.argmax(el, 1), jnp.argmax(el[:, :NO_EL], 1), \
            jnp.argmax(di, 1), jnp.argmax(di[:, :NO_DI], 1)

    @jax.jit
    def features(batch):
        return utils.get_mag_phase_features(mix(batch), hparams=hp)

    return dict(grad_step=grad_step, eval_wave=eval_wave, features=features, losses_x=losses_x,
                render=jax.jit(render), wave=jax.jit(mix))


def tree_save(path, tree):
    import jax
    import numpy as np
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    arrs = {f'{i:04d}': np.asarray(v) for i, (_, v) in enumerate(leaves)}
    names = [jax.tree_util.keystr(p) for p, _ in leaves]
    with atomic_output(path, 'wb') as f:
        np.savez(f, __names__=np.array(names), **arrs)


def tree_load(path, like):
    import jax
    import jax.numpy as jnp
    import numpy as np
    leaves, treedef = jax.tree_util.tree_flatten_with_path(like)
    with np.load(path) as z:
        names = list(z['__names__'])
        assert names == [jax.tree_util.keystr(p) for p, _ in leaves], 'tree structure differs'
        vals = [jnp.asarray(z[f'{i:04d}']) for i in range(len(leaves))]
    for (p, v), w in zip(leaves, vals):
        assert np.shape(v) == w.shape, (jax.tree_util.keystr(p), np.shape(v), w.shape)
    return jax.tree_util.tree_unflatten(treedef, vals)


def params_digest(params):
    import jax
    import numpy as np
    h = hashlib.sha256()
    for p, v in jax.tree_util.tree_flatten_with_path(params)[0]:
        h.update(jax.tree_util.keystr(p).encode())
        h.update(np.ascontiguousarray(np.asarray(v)).tobytes())
    return h.hexdigest()


def load_trained_model(ckpt):
    """Small model with the weights of one of our checkpoints (used by the evaluation wrapper)."""
    from flax import nnx
    hp, graphdef, params, rest, utils = build(SMALL)
    params = tree_load(ckpt, params)
    return nnx.merge(graphdef, params, rest), hp, params_digest(params)


# ------------------------------------------------------------------------------------------------ verify6m
def cmd_verify6m(args):
    """Official 6M checkpoint (Track B copy, read-only) through build()+forward_logits vs the existing evaluation path."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import nnx
    import phasecoder_validity_20261130 as pv
    import phasecoder_research_20261130 as rs
    import phasecoder_paperfaithful_20261202 as pf
    backend = jax.default_backend()
    checkpoint_utils, model_hparams, phasecoder_model, utils = import_official()
    worst_mpe = check_mpe(phasecoder_model)
    official = checkpoint_utils.load_model(checkpoint_path=tb.CKPT, hparams=model_hparams.HParams())
    hp, graphdef, params, rest, _ = build(MEDIUM)
    _, off_params, off_rest = nnx.split(official, nnx.Param, ...)
    assert [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_flatten_with_path(off_params)[0]] == \
        [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_flatten_with_path(params)[0]]
    params = jax.tree_util.tree_map(lambda a: a, off_params)            # our construction, official weights
    mine = nnx.merge(graphdef, params, rest)
    res = dict(backend=backend, mpe_max_abs_diff=worst_mpe, recordings={})
    for rec in ('eval/task1/recording1', 'eval/task2/recording3'):
        x16, truth, vadf, coords, info = rs.load_recording(pf.locata_source(rec), rec)
        n = min(len(x16) // FRAME, args.frames)
        frames = x16[:n * FRAME].reshape(n, FRAME, -1).astype(np.float32)
        emb = phasecoder_model.arbitrary_mic_geometry_embeddings(np.asarray(coords, np.float64), embedding_dim=256)
        feats = utils.get_mag_phase_features(jnp.asarray(frames), hparams=hp)
        o_az, o_di, o_el, o_x = checkpoint_utils.eval_step(official, feats, emb)          # existing evaluation path
        embb = jnp.broadcast_to(jnp.asarray(emb)[None], (n,) + emb.shape).astype(jnp.float32)
        l_az, l_di, l_el, m_x = jax.jit(lambda f, e: forward_logits(mine, f, e))(feats, embb)
        p = [nnx.softmax(v) for v in (l_az, l_di, l_el)]
        stored = np.load(pf.OUT / 'A/locata' / (rec.replace('/', '-') + '.npz'))['post__raw'][:n]
        r = dict(frames=int(n),
                 max_abs_diff_posteriors_vs_official=[float(jnp.max(jnp.abs(a - b))) for a, b in zip(p, (o_az, o_di, o_el))],
                 bit_identical_vs_official=[bool(np.array_equal(np.asarray(a), np.asarray(b))) for a, b in zip(p, (o_az, o_di, o_el))],
                 embedding_bit_identical=bool(np.array_equal(np.asarray(m_x), np.asarray(o_x))),
                 argmax_equal_vs_official=[bool(np.array_equal(np.argmax(np.asarray(a), 1), np.argmax(np.asarray(b), 1)))
                                           for a, b in zip(p, (o_az, o_di, o_el))],
                 max_abs_diff_azimuth_vs_stored_paperfaithful_A=float(np.max(np.abs(np.asarray(p[0]) - stored))),
                 azimuth_argmax_equal_vs_stored=bool(np.array_equal(np.argmax(np.asarray(p[0]), 1), stored.argmax(1))),
                 first_logits_azimuth=np.asarray(l_az[0]).round(5).tolist())
        res['recordings'][rec] = r
        print(rec, json.dumps({k: v for k, v in r.items() if k != 'first_logits_azimuth'}), flush=True)
    # no-source class convention of the elevation / distance heads: all-zero input (Stage-1 dropout input)
    for C in (4, 8):
        z = jnp.zeros((2, FRAME, C), jnp.float32)
        e = mpe_batch(np.random.default_rng(C).normal(size=(2, C, 3)) * 0.04).astype(np.float32)
        az, di, el, _ = checkpoint_utils.eval_step(official, utils.get_mag_phase_features(z, hparams=hp), e)
        res[f'zero_input_{C}mics_argmax'] = dict(azimuth=np.asarray(az).argmax(1).tolist(), elevation=np.asarray(el).argmax(1).tolist(),
                                                 distance=np.asarray(di).argmax(1).tolist(),
                                                 p_last=dict(az=np.asarray(az)[:, -1].round(4).tolist(), el=np.asarray(el)[:, -1].round(4).tolist(),
                                                             di=np.asarray(di)[:, -1].round(4).tolist()))
    res['state_digest_official'] = tb.state_fingerprint(official)[1]
    res['kst'] = now_kst()
    write_json(OUT / f'verify6m-{backend}.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'recordings'}, indent=1))


# ------------------------------------------------------------------------------------------------ training
def lr_at(plan, stage, i):
    """Host-side schedule (optax.warmup_cosine_decay_schedule semantics, init 0)."""
    import math
    if stage == 1:
        peak, end, warm, horizon = plan['peak_lr'], plan['end_lr'], plan['warmup'], plan['stage1_horizon']
    else:
        peak, end, warm, horizon = plan['stage2_peak_lr'], plan['stage2_end_lr'], plan['stage2_warmup'], plan['stage2_steps']
    if i < warm:
        return peak * i / warm
    t = min(1.0, (i - warm) / max(1, horizon - warm))
    return end + 0.5 * (peak - end) * (1 + math.cos(math.pi * t))


def to_device(batch):
    import jax.numpy as jnp
    return {k: jnp.asarray(v) for k, v in batch.items() if k not in ('truth', 'mics')}


class Producer(threading.Thread):
    """Background thread: deterministic micro-batches for data steps start, start+1, ... (rng seeded by the data step)."""

    def __init__(self, start, win, esc, plan, sampler, depth=2):
        super().__init__(daemon=True)
        self.step, self.win, self.esc, self.plan, self.sampler = start, win, esc, plan, sampler
        self.pool_id, self.pool = None, None
        self.q = queue.Queue(depth)
        self.stop = False
        self.wait_s = 0.0
        self.error = None

    def set_pool(self):
        s = self.sampler
        pool_id = s['first_pool'] + (self.step - s['first_step']) // s['steps_per_pool']
        if pool_id != self.pool_id:
            self.pool = None  # release decoded speech before loading the next pool
            self.pool = load_pool(train_pool_files(pool_id, self.plan['pool_utterances'], s['seed']))
            self.pool_id = pool_id

    def run(self):
        import numpy as np
        try:
            while not self.stop:
                self.set_pool()
                lo, hi = ring_needed(self.step, self.plan['steps_per_shard'], self.plan['ring_window'])
                self.wait_s += self.win.set(list(range(lo, hi + 1)))
                rng = np.random.default_rng([self.sampler['seed'], 1, self.step])
                micro = []
                for _ in range(self.plan['accumulation']):
                    C = int(rng.integers(3, 9))
                    micro.append(assemble(rng, C, self.plan['micro_batch'], self.win, self.pool, self.esc,
                                          label_empty_context=self.plan.get('label_empty_context', False),
                                          label_rir_support=self.plan.get('label_rir_support', False)))
                self.q.put((self.step, micro))
                self.step += 1
        except BaseException as e:          # surfaced in the main thread
            self.error = e
            self.q.put(None)


def build_val(fns, esc_val, *, label_empty_context=False, label_rir_support=False):
    """Fixed synthetic validation set: 64 held-out rooms (own seed), 600 dev-clean utterances, ESC-50 fold 5 for the
    noisy variant; 512 examples per microphone count 3-8 (4 chunks of 128); rng seeded by (SEED_VAL, C, variant).
    Rendered once per segment on the GPU; the SHA-256 of the rendered waveforms is logged to show it is stable."""
    import numpy as np
    win = Window()
    win.shards = {0: load_shard(VALBANK)}
    win.keys, win.counts = [0], [len(win.shards[0]['length'])]
    pool = load_pool(val_pool_files())
    sets, digest = {}, hashlib.sha256()
    for variant, esc in (('clean', None), ('noisy', esc_val)):
        if variant == 'noisy' and esc is None:
            continue
        sets[variant] = {}
        for C in range(3, 9):
            rng = np.random.default_rng([SEED_VAL, C, 0 if variant == 'clean' else 1])
            parts = []
            for _ in range(CFG['val_per_mics'] // 128):
                b = assemble(rng, C, 128, win, pool, esc, label_empty_context=label_empty_context,
                             label_rir_support=label_rir_support)
                parts.append(dict(wave=np.asarray(fns['wave'](to_device(b))), mpe=b['mpe'], lab=b['lab'], truth=b['truth']))
            sets[variant][C] = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
            digest.update(np.ascontiguousarray(sets[variant][C]['wave']).tobytes())
    return sets, digest.hexdigest()


def circ(a, b):
    import numpy as np
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


def run_val(fns, params, sets):
    import jax.numpy as jnp
    import numpy as np
    az_g, el_g, di_g = grids()
    out = {}
    for variant, by_c in sets.items():
        rows, tot = {}, []
        for C, b in by_c.items():
            r = [np.concatenate([np.asarray(v) for v in z]) for z in zip(*[
                fns['eval_wave'](params, jnp.asarray(b['wave'][i:i + 128]), jnp.asarray(b['mpe'][i:i + 128]),
                                 jnp.asarray(b['lab'][i:i + 128])) for i in range(0, len(b['lab']), 128)])]
            la, le, ld, a38, a37, e18, e17, d13, d12 = r
            loss = LOSS_W[0] * la + LOSS_W[1] * le + LOSS_W[2] * ld
            src = b['lab'][:, 0] != NO_AZ
            err = circ(az_g[a37[src]], b['truth'][src, 0])
            det = a38[src] != NO_AZ
            rows[C] = dict(loss=float(loss.mean()), loss_az=float(la.mean()), loss_el=float(le.mean()), loss_di=float(ld.mean()),
                           az_mae37=float(err.mean()), az_acc10_37=float(100 * np.mean(err <= 10)),
                           az_mae_detected=float(err[det].mean()) if det.any() else None,
                           az_acc10_detected=float(100 * np.mean(err[det] <= 10)) if det.any() else None,
                           detection_recall=float(100 * det.mean()),
                           no_source_correct_on_dropped=float(100 * np.mean(a38[~src] == NO_AZ)) if (~src).any() else None,
                           el_mae=float(np.abs(el_g[e17[src]] - b['truth'][src, 1]).mean()),
                           di_mae=float(np.abs(di_g[d12[src]] - b['truth'][src, 2]).mean()))
            tot.append(loss)
        out[variant] = dict(loss=float(np.concatenate(tot).mean()),
                            az_mae37=float(np.mean([r['az_mae37'] for r in rows.values()])),
                            az_acc10_37=float(np.mean([r['az_acc10_37'] for r in rows.values()])), by_mics=rows)
    return out


def training_model(plan):
    import jax
    import numpy as np
    jax.config.update('jax_compilation_cache_dir', str(OUT / 'jax-cache'))
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.0)
    assert jax.default_backend() == 'gpu', jax.default_backend()
    hp, graphdef, params, rest, utils = build(SMALL, seed=plan['init_seed'])
    _, _, phasecoder_model, _ = import_official()
    check_mpe(phasecoder_model)
    nparams = int(sum(np.prod(np.shape(v)) for v in jax.tree_util.tree_leaves(params)))
    assert nparams == 1533253, nparams
    return params, make_fns(graphdef, rest, hp, utils)


def publish_progress(state):
    # Ring GC may advance only past the cursor already published in state.json.
    write_json(TRAIN / 'progress.json', dict(data_step=state['data_step'],
               checkpoint_data_step=state['checkpoints'][-1]['data_step'], complete=state['complete'], kst=now_kst()))


def recover_checkpoint_files(state):
    checkpoints = state['checkpoints']
    last = checkpoints[-1]
    if any(last[k] != state[k] for k in ('stage', 'step_in_stage', 'data_step')):
        raise ValueError('Training cursor disagrees with latest checkpoint')
    for key in ('params', 'opt'):
        if not (TRAIN / last[key]).is_file():
            raise FileNotFoundError(f"Cannot resume {last['tag']}: missing committed {key} file {last[key]}")
    # Only unpublished payloads are disposable. An earlier selected checkpoint
    # may need its original Adam moments at the clean-to-noisy handoff.
    live = {c[key] for c in checkpoints for key in ('params', 'opt')}
    for path in TRAIN.iterdir():
        if path.name not in live and re.fullmatch(r'(params|opt)-s[12]-[0-9]{6,}\.npz(\.tmp)?', path.name):
            path.unlink()


def sync_cutoff_plan(plan, state):
    cutoff = state.get('stage1_cutoff_applied')
    if cutoff:
        steps = int(round(cutoff['at_step'] * plan['stage2_ratio']))
        changes = dict(stage2_steps=steps, stage2_warmup=max(1, int(round(steps * plan['stage2_warmup_ratio']))),
                       stage2_recomputed_after_cutoff=True)
        if any(plan.get(k) != v for k, v in changes.items()):
            plan.update(changes)
            write_json(TRAIN / 'plan.json', plan)


def cmd_train(args):
    import fcntl
    TRAIN.mkdir(parents=True, exist_ok=True)
    directory = os.open(TRAIN, os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train_segment(args)
    finally:
        os.close(directory)


def train_segment(args):
    plan_p, state_p = TRAIN / 'plan.json', TRAIN / 'state.json'
    if args.init:
        assert not plan_p.exists(), 'plan exists'
        bench = None
        if args.from_bench:                  # registered rule: S1 = floor(rate x 4.5 h / 1000) x 1000
            import math
            bench = json.loads((OUT / 'bench.json').read_text())
            period = max(bench['runs']['clean']['step_s'], bench['runs']['clean']['host_assemble_s'])
            rate = 0.9 / period                               # 10 % for validation / checkpoints / transfers
            args.stage1_steps = int(rate * 4.5 * 3600 // 1000) * 1000
            args.steps_per_shard = int(math.ceil(45.0 * rate))   # one new shard per >= 45 s (generation ~18-40 s)
        s1 = int(args.stage1_steps)
        s2 = int(round(s1 * CFG['stage2_ratio']))
        plan = dict(CFG, label_empty_context=True, label_rir_support=True, stage1_steps=s1,
                    stage1_horizon=int(round(s1 / CFG['stage1_fraction_of_horizon'])),
                    stage2_steps=s2, stage2_warmup=max(1, int(round(s2 * CFG['stage2_warmup_ratio']))),
                    steps_per_shard=int(args.steps_per_shard), created=now_kst(), bench=bench,
                    note='INDEPENDENT RETRAIN (reduced scale); never the authors\' checkpoint')
        write_json(plan_p, plan)
        print(json.dumps(plan, indent=1))
        return
    plan = json.loads(plan_p.read_text())
    state = json.loads(state_p.read_text()) if state_p.exists() else dict(
        stage=1, step_in_stage=0, data_step=0, segment=0, checkpoints=[], val=[], segments=[], complete=False)
    if state.get('complete'):
        publish_progress(state)
        print('training complete')
        sys.exit(10)
    if state['checkpoints']:
        recover_checkpoint_files(state)
        sync_cutoff_plan(plan, state)
        publish_progress(state)   # repair a crash between manifest and progress publication
    os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.16')
    assert os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] == '0.16'
    g0 = guards('train start')
    t_start = time.time()
    seg = dict(segment=state['segment'], start=now_kst(), start_stage=state['stage'], start_step=state['step_in_stage'],
               start_data_step=state['data_step'], guards_start=g0, pid=os.getpid())
    esc_train = load_esc({1, 2, 3, 4}) if ESC_NPZ.exists() else None
    esc_val = load_esc({5}) if ESC_NPZ.exists() else None
    if state['stage'] == 2:
        assert esc_train is not None
    # With an older manifest, start the step-indexed schedule at its exact next speech pool and RNG draw.
    sampler = state.setdefault('sampler', dict(seed=SEED_TRAIN, first_step=state['data_step'],
                                               first_pool=state['segment'], steps_per_pool=plan['val_every']))
    stage_len = (state.get('stage1_cutoff_applied', {}).get('at_step', plan['stage1_steps'])
                 if state['stage'] == 1 else plan['stage2_steps'])
    prod = Producer(state['data_step'], Window(), esc_train if state['stage'] == 2 else None, plan, sampler)
    if state['step_in_stage'] < stage_len:
        prod.set_pool()
        seg['pool_utterances'] = len(prod.pool)
        seg['pool_seconds'] = round(sum(len(u) for u in prod.pool) / FS)
    seg['host_prep_s'] = round(time.time() - t_start, 1)
    import jax
    import numpy as np
    import optax
    params, fns = training_model(plan)
    tx = optax.inject_hyperparams(optax.adamw)(learning_rate=plan['peak_lr'], **plan['adamw'])
    opt_state = tx.init(params)
    if state['checkpoints']:
        last = state['checkpoints'][-1]
        params = tree_load(TRAIN / last['params'], params)
        opt_state = tree_load(TRAIN / last['opt'], opt_state)
        if params_digest(params) != last['params_digest']:
            raise ValueError(f"Parameter digest mismatch for {last['tag']}")
        if 'opt_digest' in last and params_digest(opt_state) != last['opt_digest']:
            raise ValueError(f"Optimizer digest mismatch for {last['tag']}")
    val_sets, seg['val_wave_sha256'] = build_val(
        fns, esc_val, label_empty_context=plan.get('label_empty_context', False),
        label_rir_support=plan.get('label_rir_support', False))

    @jax.jit
    def update(params, opt_state, grads, lr):
        opt_state.hyperparams['learning_rate'] = lr
        upd, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, upd), opt_state

    def save(tag, val, recovery_only=False):
        pfile, ofile = f'params-{tag}.npz', f'opt-{tag}.npz'
        tree_save(TRAIN / pfile, params)
        tree_save(TRAIN / ofile, opt_state)
        state['checkpoints'].append(dict(tag=tag, stage=state['stage'], step_in_stage=state['step_in_stage'],
                                         data_step=state['data_step'], params=pfile, opt=ofile,
                                         params_digest=params_digest(params), opt_digest=params_digest(opt_state), kst=now_kst(), val=val,
                                         recovery_only=recovery_only))
        write_json(state_p, state)
        publish_progress(state)

    def validate():
        t0 = time.time()
        v = run_val(fns, params, val_sets)
        v.update(stage=state['stage'], step_in_stage=state['step_in_stage'], data_step=state['data_step'], kst=now_kst(),
                 seconds=round(time.time() - t0, 1))
        state['val'].append(v)
        print('VAL', json.dumps({k: (v[k]['loss'], v[k]['az_mae37'], v[k]['az_acc10_37']) for k in ('clean', 'noisy') if k in v}),
              flush=True)
        return {k: dict(loss=v[k]['loss'], az_mae37=v[k]['az_mae37'], az_acc10_37=v[k]['az_acc10_37'])
                for k in ('clean', 'noisy') if k in v}

    if not state['checkpoints']:                             # step-0 reference (random init; never reported as a result)
        save('s1-000000', validate())
    if state['step_in_stage'] < stage_len:
        prod.start()
    deadline = t_start + 60 * args.minutes
    log_every, t_log, n_log, losses_log = 200, time.time(), 0, []
    while state['step_in_stage'] < stage_len:
        item = prod.q.get()
        if item is None:
            raise prod.error
        dstep, micro = item
        assert dstep == state['data_step']
        grads, loss_sum = None, 0.0
        for mb in micro:
            loss, g = fns['grad_step'](params, to_device(mb))
            grads = g if grads is None else jax.tree_util.tree_map(lambda a, b: a + b, grads, g)
            loss_sum += loss
        grads = jax.tree_util.tree_map(lambda a: a / len(micro), grads)
        lr = lr_at(plan, state['stage'], state['step_in_stage'])
        params, opt_state = update(params, opt_state, grads, np.float32(lr))
        state['step_in_stage'] += 1
        state['data_step'] += 1
        losses_log.append(loss_sum)
        n_log += 1
        if state['step_in_stage'] % 50 == 0:
            publish_progress(state)
        if n_log == log_every:
            ls = float(np.mean([float(x) for x in losses_log])) / len(micro)
            dt = time.time() - t_log
            mem = jax.devices()[0].memory_stats() or {}
            print(f"TRAIN stage {state['stage']} step {state['step_in_stage']} data {state['data_step']} loss {ls:.4f} "
                  f"lr {lr:.3e} {n_log / dt:.2f} steps/s {512 * n_log / dt:.0f} ex/s ring_wait {prod.wait_s:.0f}s "
                  f"peak_gpu {mem.get('peak_bytes_in_use', 0) / 2**30:.2f}GiB rss {rss_mb()}MB {now_kst()}", flush=True)
            seg.setdefault('train_log', []).append(dict(stage=state['stage'], step=state['step_in_stage'], loss=ls,
                                                        lr=lr, steps_per_s=n_log / dt))
            t_log, n_log, losses_log = time.time(), 0, []
            guards('train')
        done_stage = state['step_in_stage'] >= stage_len
        if state['stage'] == 1 and args.stage1_cutoff and not done_stage and \
                datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(args.stage1_cutoff):
            done_stage = True
            stage_len = state['step_in_stage']
            state['stage1_cutoff_applied'] = dict(at_step=state['step_in_stage'], planned=plan['stage1_steps'], kst=now_kst())
        out_of_time = time.time() > deadline
        scheduled = state['step_in_stage'] % plan['val_every'] == 0 or done_stage
        if scheduled or out_of_time:
            save(f"s{state['stage']}-{state['step_in_stage']:06d}", validate(), recovery_only=not scheduled)
        if out_of_time:
            break
    prod.stop = True
    # A committed terminal step can be resumed here, before taking another batch.
    if state['step_in_stage'] >= stage_len and state['stage'] == 1:
        sync_cutoff_plan(plan, state)
        cands = [c for c in state['checkpoints'] if c['stage'] == 1 and c['step_in_stage'] > 0
                 and not c.get('recovery_only')]
        best = min(cands, key=lambda c: c['val']['clean']['loss'])
        state['stage1_selected'] = best['tag']
        if esc_train is None:
            state['complete'], state['final'] = True, best['tag']
            state['final_note'] = 'Stage 2 skipped (no distractor set); final = best Stage-1 checkpoint'
        else:
            params = tree_load(TRAIN / best['params'], params)
            if params_digest(params) != best['params_digest']:
                raise ValueError(f"Parameter digest mismatch for selected checkpoint {best['tag']}")
            opt_path = TRAIN / best['opt']
            if not opt_path.is_file():
                raise FileNotFoundError(f"Stage 2 requires the selected clean checkpoint's Adam state: {opt_path}")
            opt_state = tree_load(opt_path, opt_state)
            if 'opt_digest' in best and params_digest(opt_state) != best['opt_digest']:
                raise ValueError(f"Optimizer digest mismatch for selected checkpoint {best['tag']}")
            state['stage'], state['step_in_stage'] = 2, 0
            save('s2-000000', validate())          # the selected Stage-1 weights: the next segment resumes from here
    elif state['step_in_stage'] >= stage_len:
        state['complete'], state['final'] = True, state['checkpoints'][-1]['tag']
    mem = jax.devices()[0].memory_stats() or {}
    seg.update(end=now_kst(), end_stage=state['stage'], end_step=state['step_in_stage'], end_data_step=state['data_step'],
               seconds=round(time.time() - t_start), ring_wait_s=round(prod.wait_s), peak_gpu_bytes=mem.get('peak_bytes_in_use'),
               gpu_bytes_limit=mem.get('bytes_limit'), rss_mb=rss_mb(), guards_end=guards('train end'))
    state['segments'].append(seg)
    state['segment'] += 1
    write_json(state_p, state)
    publish_progress(state)
    print('SEGMENT', json.dumps({k: v for k, v in seg.items() if k != 'train_log'}), flush=True)
    sys.exit(10 if state['complete'] else 0)


# ------------------------------------------------------------------------------------------------ bench
def cmd_bench(args):
    """Throughput and memory of the training step on fixed shards (the ring's first shards or the validation bank)."""
    import jax
    import numpy as np
    import optax
    from scipy.signal import fftconvolve
    assert os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION') == '0.16'
    jax.config.update('jax_compilation_cache_dir', str(OUT / 'jax-cache'))
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.0)
    win = Window()
    win.shards = {0: load_shard(VALBANK)}
    win.keys, win.counts = [0], [len(win.shards[0]['length'])]
    pool = load_pool(val_pool_files(200))
    esc = load_esc({5}) if ESC_NPZ.exists() else None
    hp, graphdef, params, rest, utils = build(SMALL)
    fns = make_fns(graphdef, rest, hp, utils)
    tx = optax.inject_hyperparams(optax.adamw)(learning_rate=1e-4, **CFG['adamw'])
    opt_state = tx.init(params)

    @jax.jit
    def update(params, opt_state, grads, lr):
        opt_state.hyperparams['learning_rate'] = lr
        upd, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, upd), opt_state
    rng = np.random.default_rng(0)
    # renderer vs scipy (float64) on a few examples
    b = assemble(rng, 6, 8, win, pool, None)
    y = np.asarray(fns['render'](jax.numpy.asarray(b['spc']), jax.numpy.asarray(b['rir'])))
    ref = np.stack([np.stack([fftconvolve(b['spc'][i].astype(np.float64), b['rir'][i, c].astype(np.float64))[LH - 1:LH - 1 + FRAME]
                              for c in range(6)], axis=1) for i in range(8)])
    rel = float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))
    print('render vs scipy max abs / max ref', rel, flush=True)
    res = dict(render_rel_err=rel, runs={})
    for stage, e in (('clean', None), ('noisy', esc)):
        if stage == 'noisy' and e is None:
            continue
        t_host = time.time()
        micro = [assemble(rng, C, CFG['micro_batch'], win, pool, e) for C in (8, 3, 5, 7)]
        host = time.time() - t_host
        for rep in range(3):
            t0 = time.time()
            grads = None
            for mb in micro:
                loss, g = fns['grad_step'](params, to_device(mb))
                grads = g if grads is None else jax.tree_util.tree_map(lambda a, b: a + b, grads, g)
            params, opt_state = update(params, opt_state, grads, np.float32(1e-4))
            jax.block_until_ready(params)
            dt = time.time() - t0
            print(stage, 'rep', rep, 'step s', round(dt, 3), 'host s', round(host, 3), flush=True)
        mem = jax.devices()[0].memory_stats()
        res['runs'][stage] = dict(step_s=dt, host_assemble_s=host, peak_gpu_gib=mem['peak_bytes_in_use'] / 2 ** 30,
                                  limit_gib=mem['bytes_limit'] / 2 ** 30)
    res['kst'] = now_kst()
    write_json(OUT / 'bench.json', res)
    print(json.dumps(res, indent=1))


def cmd_status(args):
    s = json.loads((TRAIN / 'state.json').read_text())
    print(json.dumps({k: v for k, v in s.items() if k not in ('val', 'segments', 'checkpoints')}, indent=1))
    for v in s['val'][-5:]:
        print(v['stage'], v['step_in_stage'], {k: round(v[k]['loss'], 4) for k in ('clean', 'noisy') if k in v},
              {k: round(v[k]['az_mae37'], 2) for k in ('clean', 'noisy') if k in v})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('verify6m')
    p.add_argument('--frames', type=int, default=24)
    p = sub.add_parser('rirgen')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--ahead', type=int, default=CFG['ring_ahead'])
    p = sub.add_parser('valbank')
    p.add_argument('--workers', type=int, default=3)
    sub.add_parser('esc50')
    sub.add_parser('bench')
    p = sub.add_parser('train')
    p.add_argument('--minutes', type=float, default=55)
    p.add_argument('--init', action='store_true')
    p.add_argument('--stage1-steps', type=int)
    p.add_argument('--steps-per-shard', type=int)
    p.add_argument('--from-bench', action='store_true')
    p.add_argument('--stage1-cutoff', default=None, help='ISO time with zone; Stage 1 ends at the first step after it')
    sub.add_parser('status')
    args = ap.parse_args()
    dict(verify6m=cmd_verify6m, rirgen=cmd_rirgen, valbank=cmd_valbank, esc50=cmd_esc50, bench=cmd_bench, train=cmd_train,
         status=cmd_status)[args.cmd](args)


if __name__ == '__main__':
    main()
