"""SPATEX research follow-up on LOCATA DICIT (horizontal linear array), PROTOCOL.md block
"Outcome 2026-11-30 23:31 KST: SPATEX research checks ... and one registered follow-up" (commit 8994ea69f).

Order of work (each step writes a timestamped JSON under .artifacts/outputs/spatex-research-20261130/dicit/):
  inventory  zip directory of the official LOCATA dev.zip (Zenodo record 3630471) by HTTP range reads; members of
             dev task1/task2 for the DICIT array only                                           [stdlib, 1 connection]
  fetch      download those members read-only (at most 2 connections), CRC-32 against the zip directory, SHA-256;
             --text-only first (geometry, positions, timestamps, VAD), audio afterwards        [stdlib]
  subset     microphone subset fixed from the official geometry before any audio is processed  [env/spatex]
  plan       sweep / rotation settings and the lag rule, written before the lag check          [any]
  lagcheck   dry-source alignment lag versus the propagation delay from the official positions;
             exclusions decided here, before any SPATEX output exists                          [env/spatex, CPU]
  run        official pact.inference.extract on CPU (2 threads): true azimuth per target, steering sweep,
             frame rotations                                                                  [env/spatex, CPU]
  analyze    least-squares projection on the dry loudspeaker signals (same Projector as the NAO test), criterion
  record     evidence/inputs/spatex-research-dicit-20261130.json
Data are written to the NEW folder .artifacts/data/locata-dicit-dev/ (never to .artifacts/data/locata).
"""
import argparse
import binascii
import concurrent.futures as cf
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import urllib.request
import zipfile
import zlib

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
ART = (PKG / '.artifacts').resolve()
DATA = ART / 'data/locata-dicit-dev'
OUT = ART / 'outputs/spatex-research-20261130/dicit'
EVIDENCE = PKG / 'evidence/inputs/spatex-research-dicit-20261130.json'
DEV_ZIP_URL = 'https://zenodo.org/records/3630471/files/dev.zip'
UA = 'research-client (read-only)'
ARRAY = 'dicit'
SR = 8000
C = 343.0
MAX_CONNECTIONS = 2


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


# ----------------------------------------------------------------------------------------------------------------
# inventory / fetch (stdlib only)
# ----------------------------------------------------------------------------------------------------------------

class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file via HTTP Range requests."""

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
        data = get_range(self.url, self.pos, n)
        self.pos += n
        self.requests += 1
        self.bytes += n
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def get_range(url, start, length, tries=5):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{start + length - 1}',
                                                       'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=900) as r:
                assert r.status == 206, r.status
                data = r.read()
            assert len(data) == length, (len(data), length)
            return data
        except Exception:                                            # noqa: BLE001 - retry slow Zenodo reads
            if attempt == tries - 1:
                raise
            time.sleep(10 * (attempt + 1))


def wanted(name):
    parts = name.split('/')
    if '__MACOSX' in parts or name.endswith('/'):
        return False
    return ARRAY in parts and any(p in ('task1', 'task2') for p in parts)


def cmd_inventory(args):
    req = urllib.request.Request(DEV_ZIP_URL, method='HEAD', headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        size = int(r.headers['Content-Length'])
    f = HTTPRangeFile(DEV_ZIP_URL, size)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16))
    rows = [dict(name=i.filename, size=i.file_size, compressed=i.compress_size, crc32=f'{i.CRC:08x}',
                 offset=i.header_offset, method=i.compress_type)
            for i in z.infolist() if wanted(i.filename)]
    arrays = sorted({p for i in z.infolist() for p in i.filename.split('/')[3:4] if 'task' in i.filename})
    doc = dict(written=now(), url=DEV_ZIP_URL, zip_bytes=size, range_requests=f.requests, bytes_read=f.bytes,
               arrays_seen_in_dev_zip=arrays, members=rows, members_bytes=sum(r['size'] for r in rows),
               members_compressed_bytes=sum(r['compressed'] for r in rows))
    write_json(OUT / 'inventory.json', doc)
    print(json.dumps({k: v for k, v in doc.items() if k != 'members'}, indent=1))
    for r in rows:
        print(r['name'], r['size'], r['compressed'])


def local_path(name):
    parts = name.split('/')
    i = next(k for k, p in enumerate(parts) if p in ('task1', 'task2'))
    rel = Path('dev', *parts[i:])
    assert not any(p in ('..', '.') for p in rel.parts) and len(rel.parts) == 5 and rel.parts[3] == ARRAY, rel
    return DATA / rel


def fetch_member(m):
    dest = local_path(m['name'])
    if dest.exists():
        return m['name'], 'present'
    head = get_range(DEV_ZIP_URL, m['offset'], 30)
    sig, _, _, method, _, _, _, _, _, nlen, xlen = struct.unpack('<IHHHHHIIIHH', head)
    assert sig == 0x04034b50
    data = get_range(DEV_ZIP_URL, m['offset'] + 30 + nlen + xlen, m['compressed'])
    if method == 8:
        data = zlib.decompress(data, -15)
    else:
        assert method == 0, method
    assert len(data) == m['size'] and f'{binascii.crc32(data) & 0xffffffff:08x}' == m['crc32'], m['name']
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    tmp.write_bytes(data)
    tmp.rename(dest)
    return m['name'], len(data)


def cmd_fetch(args):
    inv = json.loads((OUT / 'inventory.json').read_text())
    members = [m for m in inv['members'] if not args.text_only or not m['name'].endswith('.wav')]
    members.sort(key=lambda m: -m['compressed'])
    t0 = time.time()
    with cf.ThreadPoolExecutor(min(MAX_CONNECTIONS, args.workers)) as ex:
        for name, res in ex.map(fetch_member, members):
            print(name, res, flush=True)
    rows = []
    for m in inv['members']:
        p = local_path(m['name'])
        if not p.exists():
            continue
        crc, size = 0, 0
        with open(p, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                crc = zlib.crc32(block, crc)
                size += len(block)
        assert size == m['size'] and f'{crc & 0xffffffff:08x}' == m['crc32'], m['name']
        rows.append(dict(member=m['name'], file=str(p.relative_to(DATA)), bytes=size, crc32=m['crc32'],
                         sha256=sha256_file(p)))
    write_json(DATA / 'manifest.json', rows)
    write_json(OUT / ('fetched-text.json' if args.text_only else 'fetched.json'),
               dict(written=now(), seconds=time.time() - t0, connections=min(MAX_CONNECTIONS, args.workers),
                    files=len(rows), bytes=sum(r['bytes'] for r in rows), manifest='data/locata-dicit-dev/manifest.json'))
    print(len(rows), 'members verified (CRC-32 of the zip directory, SHA-256 recorded)')


# ----------------------------------------------------------------------------------------------------------------
# geometry, subset, plan
# ----------------------------------------------------------------------------------------------------------------

def read_table(path):
    import numpy as np
    with open(path) as f:
        header = f.readline().split()
    a = np.loadtxt(path, skiprows=1, ndmin=2)
    return {k: a[:, i] for i, k in enumerate(header)}


def recordings():
    return sorted(str(p.parent.relative_to(DATA)) for p in DATA.glob(f'dev/task*/recording*/{ARRAY}/position_array_{ARRAY}.txt'))


def manifest_hashes():
    return {r['file']: r['sha256'] for r in json.loads((DATA / 'manifest.json').read_text())}


def checked(rec_dir, name, hashes, used):
    p = DATA / rec_dir / name
    key = str(Path(rec_dir) / name)
    got = sha256_file(p)
    assert hashes[key] == got, key
    used[key] = got
    return p


def geometry(rec_dir, hashes=None, used=None):
    """Official geometry: local microphone coordinates R'(mic - p) and source positions R'(h - p) (get_truth.m)."""
    import numpy as np
    hashes = hashes if hashes is not None else manifest_hashes()
    used = used if used is not None else {}
    arr = read_table(checked(rec_dir, f'position_array_{ARRAY}.txt', hashes, used))
    R = np.stack([arr[f'rotation_{i}{j}'] for i in (1, 2, 3) for j in (1, 2, 3)], -1).reshape(-1, 3, 3)
    p = np.column_stack([arr[k] for k in 'xyz'])
    n_mics = max(int(k[3:].split('_')[0]) for k in arr if k.startswith('mic') and k.endswith('_x'))
    mw = np.stack([np.column_stack([arr[f'mic{i}_{k}'] for k in 'xyz']) for i in range(1, n_mics + 1)], 1)
    local = np.einsum('tji,tmj->tmi', R, mw - p[:, None])
    finite = np.isfinite(local).all(axis=(1, 2)) & np.isfinite(R).all(axis=(1, 2)) & np.isfinite(p).all(axis=1)
    rigid = float(np.abs(local[finite] - local[finite].mean(0)).max())
    static = float(max(np.abs(R[finite] - R[finite][0]).max(), np.abs(p[finite] - p[finite][0]).max()))
    names = sorted(f.name[len('position_source_'):-4] for f in (DATA / rec_dir).glob('position_source_*.txt'))
    src = []
    for name in names:
        s = read_table(checked(rec_dir, f'position_source_{name}.txt', hashes, used))
        h = np.column_stack([s[k] for k in 'xyz'])
        hf = np.isfinite(h).all(axis=1)
        src.append(dict(name=name, local=(R[finite][0].T @ (h[hf][0] - p[finite][0])).tolist(),
                        world=h[hf][0].tolist(), moved_m=float(np.abs(h[hf] - h[hf][0]).max())))
    return dict(mic_local=local[finite].mean(0), rigid_dev_m=rigid, static_dev=static, n_mics=n_mics,
                array_world=p[finite][0].tolist(), sources=src, rows=int(len(p)), finite_rows=int(finite.sum()))


def uniform_runs(xs, tol=1e-3):
    """All index sets forming an equally spaced run along sorted positions xs (metres), any stride."""
    import numpy as np
    order = np.argsort(xs)
    x = np.asarray(xs)[order]
    runs = []
    n = len(x)
    for i in range(n):
        for j in range(i + 1, n):
            d = x[j] - x[i]
            if d <= 0:
                continue
            members = [i, j]
            nxt = x[j] + d
            while True:
                k = np.argmin(np.abs(x - nxt))
                if abs(x[k] - nxt) <= tol:
                    members.append(int(k))
                    nxt += d
                else:
                    break
            runs.append(dict(spacing_m=float(d), idx=[int(order[m]) for m in members]))
    return runs


def cmd_subset(args):
    """Fixed from the official geometry of every recording, before any audio is read."""
    import numpy as np
    recs = recordings()
    geos = {r: geometry(r) for r in recs}
    ref = geos[recs[0]]['mic_local']
    same = {r: float(np.abs(g['mic_local'] - ref).max()) for r, g in geos.items()}
    loc = ref
    centred = loc - loc.mean(0)
    # principal axis of the array and the horizontal line (z within 1 cm of the median z)
    zline = np.abs(loc[:, 2] - np.median(loc[:, 2])) < 0.01
    u, s, vt = np.linalg.svd(centred[zline], full_matrices=False)
    axis = vt[0]
    along = centred @ axis
    runs = [r for r in uniform_runs(list(along[zline]))]
    line_idx = np.flatnonzero(zline)
    cands = []
    for r in runs:
        idx = [int(line_idx[i]) for i in r['idx']]
        if 0.025 - 1e-4 <= r['spacing_m'] <= 0.08 + 1e-4:
            cands.append(dict(idx=sorted(idx), spacing_m=r['spacing_m'], n=len(idx)))
    # rule: 8 microphones if possible (a run longer than 8 -> its most central 8), else the most microphones;
    # ties -> smallest |centre offset| from the array centre, then the smaller spacing
    def key(c):
        return (-min(c['n'], 8), abs(float(np.mean(along[c['idx']]))), c['spacing_m'])
    best = None
    for c in sorted(cands, key=key):
        idx = sorted(c['idx'], key=lambda i: along[i])
        if len(idx) > 8:
            offs = [abs(float(np.mean(along[idx[s:s + 8]]))) for s in range(len(idx) - 7)]
            s0 = int(np.argmin(offs))
            idx = idx[s0:s0 + 8]
        best = dict(mics_1based=[i + 1 for i in idx], spacing_m=c['spacing_m'], n=len(idx))
        break
    doc = dict(
        written=now(), rule='8 microphones of the horizontal line with one uniform spacing inside 2.5-8 cm; if none, '
                            'the uniform horizontal subset with the most microphones (ties: most central, then smaller '
                            'spacing); fixed from position_array_dicit.txt (local R\'(mic - p)) before any audio is read',
        recordings=recs, geometry_identical_across_recordings_max_dev_m=same,
        n_mics=int(len(loc)), mic_local_m=np.round(loc, 5).tolist(),
        horizontal_line_mics_1based=[int(i) + 1 for i in np.flatnonzero(zline)],
        line_axis_local=axis.tolist(), positions_along_axis_m=np.round(along, 4).tolist(),
        candidate_runs=[dict(mics_1based=[i + 1 for i in sorted(c['idx'])], spacing_m=round(c['spacing_m'], 4))
                        for c in sorted(cands, key=key)],
        chosen=best)
    if best is None or best['n'] < 8:
        doc['reason'] = 'no 8-microphone uniform run with spacing in 2.5-8 cm exists on the DICIT line'
    write_json(OUT / 'subset.json', doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ('mic_local_m',)}, indent=1))


PLAN = dict(
    sweep_deg=list(range(0, 360, 30)),
    rotations_deg=[90, 180, 270],
    sweep_note='CPU only (registration): 30-degree steering grid (12 directions) per recording instead of the 5-degree '
               'GPU grid of the NAO test; the true azimuths themselves are the primary runs',
    lag_rule=('lag = peak tap of the coarse least-squares FIR (dry source -> centre microphone of the subset, lags -256..'
              '1023 samples at 8 kHz, the Projector of the NAO test); tau = direct-path delay |h - mic| / 343 m/s from '
              'the official positions; offset = lag - tau. A source is implausible if offset < -4 samples (sound before '
              'emission), offset > 800 samples (more than 100 ms system latency), or, with several sources, its offset '
              'differs from the recording median offset by more than 16 samples (2 ms; the latency is common to one '
              'recording). A target case is excluded if any source of its recording is implausible (the projection '
              'uses all sources).'),
    criterion='in at least 80 % of the (non-excluded) target cases the target changes by >= -3 dB and, where '
              'interferers are present, every interferer is suppressed by >= 10 dB (change <= -10 dB)',
    excerpt='whole recordings, as in the NAO test')


def cmd_plan(args):
    write_json(OUT / 'plan.json', dict(written=now(), **PLAN))
    print(json.dumps(PLAN, indent=1))


# ----------------------------------------------------------------------------------------------------------------
# audio
# ----------------------------------------------------------------------------------------------------------------

def setup_base():
    sys.path.insert(0, str(PKG / 'recipes'))
    import spatex_research_20261130 as base                  # noqa: E402  read-only reuse of the NAO-test code
    torch = base.setup(2)
    return base, torch


def load_audio(torch, rec_dir, mics_1based):
    import numpy as np
    import soundfile as sf
    import torchaudio
    hashes, used = manifest_hashes(), {}
    geo = geometry(rec_dir, hashes, used)
    a, sr = sf.read(str(checked(rec_dir, f'audio_array_{ARRAY}.wav', hashes, used)), dtype='float64', always_2d=True)
    assert sr == 48000 and a.shape[1] == geo['n_mics'], (sr, a.shape)
    sigs, length_diff = [], {}
    for s in geo['sources']:
        x, ssr = sf.read(str(checked(rec_dir, f"audio_source_{s['name']}.wav", hashes, used)), dtype='float64')
        assert ssr == 48000 and x.ndim == 1, (ssr, x.shape)
        diff = len(x) - len(a)
        if abs(diff) > 48:
            raise ValueError(f"{rec_dir} {s['name']}: source length {len(x)} != array length {len(a)}")
        x = x[:len(a)] if diff > 0 else np.pad(x, (0, -diff))           # end-trim / end-pad of <= 1 ms, recorded
        length_diff[s['name']] = int(diff)
        sigs.append(x)
    sel = [m - 1 for m in mics_1based]
    rs = torchaudio.transforms.Resample(48000, SR)
    x8 = rs(torch.from_numpy(a[:, sel].T.astype(np.float32).copy()))
    s8 = rs(torch.from_numpy(np.stack(sigs).astype(np.float32)))
    return dict(x8=x8, s8=s8, geo=geo, mic_local=geo['mic_local'][sel], files=used, n48=len(a),
                source_minus_array_length_48k=length_diff)


def directions(geo, mic_local):
    import numpy as np
    out = []
    c = mic_local.mean(0)
    for s in geo['sources']:
        d = np.asarray(s['local']) - c
        out.append(dict(source=s['name'], azimuth_deg=float(np.degrees(np.arctan2(d[0], d[1])) % 360),
                        elevation_deg=float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))),
                        distance_m=float(np.linalg.norm(d)), moved_m=s['moved_m']))
    return out


def cmd_lagcheck(args):
    import numpy as np
    base, torch = setup_base()
    sub = json.loads((OUT / 'subset.json').read_text())['chosen']
    mics = sub['mics_1based']
    centre = mics[len(mics) // 2 - 1] if len(mics) % 2 == 0 else mics[len(mics) // 2]
    rows, excluded = [], []
    for rec in recordings():
        d = load_audio(torch, rec, mics)
        ci = mics.index(centre)
        proj_lags = base.Projector.__new__(base.Projector)
        s = d['s8'].double().numpy()
        ref = d['x8'][ci].double().numpy()
        coarse = np.arange(*base.LS_SEARCH)
        lags = []
        for k in range(len(s)):
            Dc = base.shifted_design(s[k], coarse)
            g = np.linalg.solve(Dc.T @ Dc + 1e-9 * np.eye(len(coarse)) * (s[k] ** 2).sum(), Dc.T @ ref)
            lags.append(int(coarse[np.argmax(np.abs(g))]))
            del Dc
        mic = d['geo']['mic_local'][centre - 1]
        taus = [float(np.linalg.norm(np.asarray(src['local']) - mic) / C * SR) for src in d['geo']['sources']]
        offs = [l - t for l, t in zip(lags, taus)]
        med = float(np.median(offs))
        srcs = []
        for k, src in enumerate(d['geo']['sources']):
            bad = []
            if offs[k] < -4:
                bad.append('before emission')
            if offs[k] > 800:
                bad.append('latency > 100 ms')
            if len(offs) > 1 and abs(offs[k] - med) > 16:
                bad.append('differs from the recording median offset by > 2 ms')
            srcs.append(dict(source=src['name'], lag_samples=lags[k], tau_samples=round(taus[k], 2),
                             offset_samples=round(offs[k], 2), implausible=bad))
        rec_bad = any(x['implausible'] for x in srcs)
        rows.append(dict(recording=rec, reference_mic_1based=centre, sources=srcs, recording_excluded=rec_bad,
                         source_minus_array_length_48k=d['source_minus_array_length_48k'],
                         seconds=d['x8'].shape[1] / SR, files_sha256=d['files']))
        if rec_bad:
            excluded.append(rec)
        print(rec, [(x['source'], x['lag_samples'], x['tau_samples'], x['implausible']) for x in srcs], flush=True)
    write_json(OUT / 'lagcheck.json', dict(written=now(), rule=PLAN['lag_rule'], rows=rows, excluded_recordings=excluded,
                                           note='decided before any SPATEX output of the DICIT data exists'))


def cmd_run(args):
    import numpy as np
    base, torch = setup_base()
    assert not any((OUT / 'run').glob('*.npz')) or args.resume
    sub = json.loads((OUT / 'subset.json').read_text())['chosen']
    lag = json.loads((OUT / 'lagcheck.json').read_text())
    plan = json.loads((OUT / 'plan.json').read_text())
    mics = sub['mics_1based']
    model = base.load(torch, 'cpu')
    res = dict(started=now(), mics_1based=mics, recordings={}, environment=base.environment(torch))
    for row in lag['rows']:
        rec = row['recording']
        out = OUT / 'run' / (rec.replace('/', '_') + '.npz')
        d = load_audio(torch, rec, mics)
        geo8 = d['mic_local']
        dirs = directions(d['geo'], geo8)
        info = dict(excluded_by_lagcheck=row['recording_excluded'], directions=dirs, samples_8k=int(d['x8'].shape[1]),
                    seconds=d['x8'].shape[1] / SR, mic_local_subset_m=geo8.tolist(), timings={})
        if out.exists() and args.resume:
            res['recordings'][rec] = dict(info, resumed=True)
            continue
        base.guard_memory()
        run = lambda az, xyz=geo8: base.extract(model, d['x8'], torch.as_tensor(xyz, dtype=torch.float32), az).float()
        t0 = time.perf_counter()
        primary = torch.stack([run(x['azimuth_deg']) for x in dirs]).numpy()
        info['timings']['primary_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        rot = torch.stack([torch.stack([run((x['azimuth_deg'] - phi) % 360, base.rotate_z(geo8, phi))
                                        for phi in plan['rotations_deg']]) for x in dirs]).numpy()
        info['timings']['rotation_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        sweep = torch.stack([run(float(a)) for a in plan['sweep_deg']]).numpy()
        info['timings']['sweep_s'] = time.perf_counter() - t0
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, primary=primary, rotation=rot, sweep=sweep)
        info['outputs'] = {k: dict(shape=list(v.shape), **base.bad_counts(v))
                           for k, v in (('primary', primary), ('rotation', rot), ('sweep', sweep))}
        info['npz'] = str(out.relative_to(ART))
        res['recordings'][rec] = info
        write_json(OUT / 'run.json', res)
        print(rec, info['timings'], {k: (v['nan'], v['inf'], v['clipped_abs_ge_1']) for k, v in info['outputs'].items()},
              flush=True)
    res['finished'] = now()
    write_json(OUT / 'run.json', res)


def cmd_analyze(args):
    import numpy as np
    base, torch = setup_base()
    sub = json.loads((OUT / 'subset.json').read_text())['chosen']
    lag = json.loads((OUT / 'lagcheck.json').read_text())
    plan = json.loads((OUT / 'plan.json').read_text())
    mics = sub['mics_1based']
    from src.training.eval_doa_preservation import estimate_doa_srp_phat
    circ = lambda a, b: float(abs((a - b + 180) % 360 - 180))
    res = dict(method='as the NAO test: joint least-squares FIR projection on the dry loudspeaker signals, 512 taps from '
                      '64 before the direct-path peak, peak located on the centre microphone; null control with the '
                      'first source circularly shifted by half its length', recordings={}, cases=[])
    for row in lag['rows']:
        rec = row['recording']
        d = load_audio(torch, rec, mics)
        geo8 = d['mic_local']
        dirs = directions(d['geo'], geo8)
        x = d['x8'].double().numpy()
        s = d['s8'].double().numpy()
        K = len(s)
        ci = len(mics) // 2 - 1 if len(mics) % 2 == 0 else len(mics) // 2
        z = np.load(OUT / 'run' / (rec.replace('/', '_') + '.npz'))
        proj = base.Projector(s, x[ci])
        null = base.Projector(np.stack([np.roll(s[0], len(s[0]) // 2)] + [s[k] for k in range(1, K)]), x[ci])
        cin, rin = proj.components(x)
        cn, _ = null.components(x)
        info = dict(excluded_by_lagcheck=row['recording_excluded'], peak_lag_samples=proj.peak_lag,
                    input=base.energy_summary(cin, rin, x, 0),
                    null_floor_input_db_re_total=float(10 * np.log10((cn[0] ** 2).sum() / (x ** 2).sum())),
                    srp_phat_truth_check=[dict(source=dirs[k]['source'], true_azimuth_deg=dirs[k]['azimuth_deg'],
                                               est_azimuth_deg=estimate_doa_srp_phat(cin[k], geo8, SR)['est_azim_deg'])
                                          for k in range(K)])
        sweep = []
        for j, a in enumerate(plan['sweep_deg']):
            cz, rz = proj.components(z['sweep'][j].astype(np.float64))
            sweep.append(dict(azimuth_deg=a, source_energy_db_re_input=[
                float(10 * np.log10((cz[k] ** 2).sum() / (cin[k] ** 2).sum())) for k in range(K)],
                total_db_re_input=float(10 * np.log10((z['sweep'][j].astype(np.float64) ** 2).sum() / (x ** 2).sum()))))
        info['sweep'] = sweep
        for k in range(K):
            y = z['primary'][k].astype(np.float64)
            cy, ry = proj.components(y)
            ein, eout = base.energy_summary(cin, rin, x, k), base.energy_summary(cy, ry, y, k)
            case = dict(recording=rec, target=dirs[k]['source'], azimuth_deg=dirs[k]['azimuth_deg'],
                        elevation_deg=dirs[k]['elevation_deg'], distance_m=dirs[k]['distance_m'], n_sources=K,
                        excluded=row['recording_excluded'],
                        target_change_db=eout['source_energy_db'][k] - ein['source_energy_db'][k],
                        interferer_change_db=[eout['source_energy_db'][i] - ein['source_energy_db'][i]
                                              for i in range(K) if i != k],
                        residual_change_db=eout['residual_db'] - ein['residual_db'],
                        target_to_rest_in_out_db=[ein['target_to_rest_db'], eout['target_to_rest_db']])
            if K > 1:
                case['target_to_interferers_in_out_db'] = [ein['target_to_interferers_db'],
                                                           eout['target_to_interferers_db']]
            case['passes'] = bool(case['target_change_db'] >= -3 and all(v <= -10 for v in case['interferer_change_db']))
            curve = [r['source_energy_db_re_input'][k] for r in sweep]
            case['sweep_argmax_deg'] = plan['sweep_deg'][int(np.argmax(curve))]
            case['sweep_argmax_error_deg'] = circ(case['sweep_argmax_deg'], dirs[k]['azimuth_deg'])
            case['sweep_max_db_re_input'] = float(max(curve))
            rots = []
            for j, phi in enumerate(plan['rotations_deg']):
                yr = z['rotation'][k, j].astype(np.float64)
                cr, rr = proj.components(yr)
                er = base.energy_summary(cr, rr, yr, k)
                rots.append(dict(rotation_deg=phi,
                                 snr_vs_unrotated_db=float(10 * np.log10((y ** 2).sum() / ((yr - y) ** 2).sum())),
                                 target_change_db=er['source_energy_db'][k] - ein['source_energy_db'][k],
                                 interferer_change_db=[er['source_energy_db'][i] - ein['source_energy_db'][i]
                                                       for i in range(K) if i != k]))
            case['frame_rotation'] = rots
            case['cues_target_component'] = base.spatial_pair_means(torch, torch.from_numpy(cy[k]), torch.from_numpy(cin[k]))
            case['cues_input_vs_target_component'] = base.spatial_pair_means(torch, torch.from_numpy(x), torch.from_numpy(cin[k]))
            case['srp_phat_output_deg'] = estimate_doa_srp_phat(y, geo8, SR)['est_azim_deg']
            case['levels'] = base.basic_checks(torch, torch.from_numpy(x).float(), torch.from_numpy(y).float())
            res['cases'].append(case)
            print(rec, dirs[k]['source'], 'az %.1f el %.1f' % (dirs[k]['azimuth_deg'], dirs[k]['elevation_deg']),
                  'target %+.1f' % case['target_change_db'], 'interf', [round(v, 1) for v in case['interferer_change_db']],
                  'argmax', case['sweep_argmax_deg'], 'rot', [round(r['target_change_db'], 1) for r in rots],
                  'PASS' if case['passes'] else 'fail', '(excluded)' if case['excluded'] else '', flush=True)
        res['recordings'][rec] = info
    used = [c for c in res['cases'] if not c['excluded']]
    n_pass = sum(c['passes'] for c in used)
    res['criterion'] = dict(text=PLAN['criterion'], cases=len(used), passing=n_pass,
                            fraction=n_pass / len(used) if used else float('nan'),
                            result='PASS' if used and n_pass / len(used) >= 0.8 else 'FAIL',
                            excluded_cases=len(res['cases']) - len(used))
    res['finished'] = now()
    write_json(OUT / 'analysis.json', res)
    print(json.dumps(res['criterion'], indent=1))


def cmd_record(args):
    load = lambda n: json.loads((OUT / n).read_text()) if (OUT / n).exists() else None
    rec = dict(label='SPATEX research follow-up on LOCATA DICIT (horizontal linear array): functional criterion for '
                     'real-data research use; no reference image, no separation-quality claim',
               registration='PROTOCOL.md "Outcome 2026-11-30 23:31 KST: SPATEX research checks ... and one registered '
                            'follow-up" (commit 8994ea69f)',
               runner=dict(file='recipes/spatex_research_dicit_20261130.py', sha256=sha256_file(Path(__file__))),
               base_runner=dict(file='recipes/spatex_research_20261130.py',
                                sha256=sha256_file(PKG / 'recipes/spatex_research_20261130.py')),
               data=dict(folder='.artifacts/data/locata-dicit-dev', manifest=json.loads((DATA / 'manifest.json').read_text())),
               inventory={k: v for k, v in (load('inventory.json') or {}).items() if k != 'members'},
               fetched=load('fetched.json'), subset=load('subset.json'), plan=load('plan.json'),
               lagcheck=load('lagcheck.json'), run=load('run.json'), analysis=load('analysis.json'),
               summary=args.summary_json and json.loads(Path(args.summary_json).read_text()), written=now())
    write_json(EVIDENCE, rec)
    print('wrote', EVIDENCE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('inventory')
    p = sp.add_parser('fetch')
    p.add_argument('--text-only', action='store_true')
    p.add_argument('--workers', type=int, default=2)
    sp.add_parser('subset')
    sp.add_parser('plan')
    sp.add_parser('lagcheck')
    p = sp.add_parser('run')
    p.add_argument('--resume', action='store_true')
    sp.add_parser('analyze')
    p = sp.add_parser('record')
    p.add_argument('--summary-json', default=None)
    args = ap.parse_args()
    {'inventory': cmd_inventory, 'fetch': cmd_fetch, 'subset': cmd_subset, 'plan': cmd_plan, 'lagcheck': cmd_lagcheck,
     'run': cmd_run, 'analyze': cmd_analyze, 'record': cmd_record}[args.cmd](args)


if __name__ == '__main__':
    main()
