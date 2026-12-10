"""PLLM render + spatial tokens (SUBSTITUTE LLM system): image-source RIRs (pyroomacoustics), 8-channel scene, frozen official
PhaseCoder-6M encoder (released checkpoint, unmodified loader / features / eval_step) on 250 ms windows at a 160 ms hop.

Stored per split (no multichannel audio is stored - disk rule):
  emb-<split>.npy     float16 (total_windows, 256): windows k = 0..K-1 with start k*2560 < N, then one all-zero window per scene
                      (every window that lies completely in the 30 s zero padding is that all-zero window, bit for bit)
  enc-<split>.npy     uint8 (total_windows, 3): encoder argmax azimuth / distance / elevation class (diagnostic only)
  index-<split>.json  scene id -> offset, K, gains
  mrir-<split>.npz    test only: per present source, gain * mean-over-channels RIR (float16 / per-RIR float32 scale, truncated at -60 dB energy), so the
                      evaluation mono input (mean of all channels, Sec. 4.2) is rebuilt exactly as sum_k conv(dry_k, mrir_k)
Run (S lease): XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 flock .artifacts/dicow-second-gpu.lock taskset -c 8-11 nice -n 10 \
  env/phasecoder-gpu/bin/python -I -B pllm_render.py --split test
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402

PKG = Path('/home/yereum/proj/multi-speaker/own/baseline')
BATCH = 128


def mem_ok():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) > 10.5 * 1024 * 1024
    return True


def disk_ok():
    st = os.statvfs('/')
    return st.f_bavail * st.f_frsize > 20.5e9


def read_dry(path, n):
    import soundfile as sf
    x, fs = sf.read(str(C.LIBRI / path), dtype='float32')
    assert fs == C.FS and x.ndim == 1
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros(n - len(x), np.float32)])


def render(sc_json, want_mrir=False):
    import pyroomacoustics as pra
    from scipy.signal import fftconvolve
    sc = json.loads(sc_json)
    N = sc['n_samples']
    x = np.zeros((N, 8), np.float32)
    pres = [s for s in sc['sources'] if not s['dropped']]
    out = dict(id=sc['id'], gains=[], mrir=[])
    if pres:
        L = np.array(sc['room'])
        room = pra.ShoeBox(L, fs=C.FS, materials=pra.Material(sc['e_abs']), max_order=sc['max_order'])
        for s in pres:
            room.add_source(np.array(s['pos']))
        mics = (np.array(sc['array_center'])[None, :] + np.array(sc['mics_rel'])).T
        room.add_microphone_array(mics)
        room.compute_rir()
        for j, s in enumerate(pres):
            dry = read_dry(s['utt'], s['n'])
            Lr = max(len(room.rir[m][j]) for m in range(8))
            h = np.zeros((8, Lr), np.float64)
            for m in range(8):
                h[m, :len(room.rir[m][j])] = room.rir[m][j]
            rev = fftconvolve(dry[None, :].astype(np.float64), h, axes=1)        # (8, n + Lr - 1)
            g = float(np.sqrt(np.mean(dry.astype(np.float64) ** 2)) / np.mean(np.sqrt(np.mean(rev ** 2, axis=1))))
            seg = (g * rev).T[: N - s['start']]
            x[s['start']: s['start'] + len(seg)] += seg.astype(np.float32)
            out['gains'].append(g)
            if want_mrir:
                hm = g * h.mean(axis=0)
                e = np.cumsum(hm[::-1] ** 2)[::-1]
                keep = int(np.searchsorted(-e, -1e-6 * e[0])) + 1                   # drop the tail below -60 dB energy
                out['mrir'].append(hm[:keep].astype(np.float32))
    out['peak'] = float(np.max(np.abs(x))) if N else 0.0
    return out, x


def windows(x):
    N = len(x)
    K = math.ceil(N / C.HOP)
    W = np.zeros((K, C.WIN, 8), np.float32)
    for k in range(K):
        seg = x[k * C.HOP: k * C.HOP + C.WIN]
        W[k, :len(seg)] = seg
    return W


class Encoder:
    """Official loader / features / eval_step on the Track-B checkpoint copy (released files + regenerated _METADATA)."""

    def __init__(self):
        sys.path.insert(0, str(PKG / 'recipes'))
        import phasecoder_trackb_20261130 as tb
        self.tb = tb
        before = {str(p.relative_to(tb.CKPT)): tb.sha256(p) for p in sorted(tb.CKPT.rglob('*')) if p.is_file()}
        assert before == json.loads((tb.OUT / 'checkpoint-A.json').read_text())['copy_sha256']
        self.cu, mh, self.pm, self.ut = tb.import_official()
        import jax
        import jax.numpy as jnp
        self.jax, self.jnp = jax, jnp
        self.hp = mh.HParams()
        self.model = self.cu.load_model(checkpoint_path=tb.CKPT, hparams=self.hp)
        _, digest = tb.state_fingerprint(self.model)
        ref = json.loads((tb.OUT / 'A/loader-check.json').read_text())['state_digest'] if (tb.OUT / 'A/loader-check.json').exists() else None
        self.digest, self.digest_ref = digest, ref
        self.backend = jax.default_backend()

    def mic_emb(self, rel):
        return self.pm.arbitrary_mic_geometry_embeddings(np.asarray(rel, np.float64), embedding_dim=self.hp.transformer_embed_dim)

    def run(self, W, emb):
        n = len(W)
        if n < BATCH:
            W = np.concatenate([W, np.zeros((BATCH - n,) + W.shape[1:], np.float32)])
        az, di, el, e = self.cu.eval_step(self.model, self.ut.get_mag_phase_features(self.jnp.array(W), hparams=self.hp), emb)
        cls = np.stack([np.asarray(az).argmax(1), np.asarray(di).argmax(1), np.asarray(el).argmax(1)], 1).astype(np.uint8)
        return np.asarray(e, np.float32)[:n], cls[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='first N scenes only (equivalence check)')
    ap.add_argument('--suffix', default='')
    a = ap.parse_args()
    lines = (C.OUT / f'data/specs-{a.split}.jsonl').read_text().splitlines()
    if a.limit:
        lines = lines[:a.limit]
    scenes = [json.loads(l) for l in lines]
    Ks = [math.ceil(sc['n_samples'] / C.HOP) for sc in scenes]
    offs = np.cumsum([0] + [k + 1 for k in Ks]).tolist()
    total = offs[-1]
    tag = a.split + a.suffix
    want_mrir = a.split == 'test'
    pool = mp.get_context('fork').Pool(a.workers)                     # fork before JAX is imported
    enc = Encoder()
    print(json.dumps(dict(backend=enc.backend, devices=[str(d) for d in enc.jax.devices()], digest=enc.digest,
                          digest_ref=enc.digest_ref, scenes=len(scenes), windows=total)), flush=True)
    E = np.lib.format.open_memmap(C.OUT / f'data/emb-{tag}.npy', mode='w+', dtype=np.float16, shape=(total, 256))
    Q = np.lib.format.open_memmap(C.OUT / f'data/enc-{tag}.npy', mode='w+', dtype=np.uint8, shape=(total, 3))
    index, mr, mr_keys = {}, [], []
    t0 = time.time()
    it = pool.imap(_render_star, [(l, want_mrir) for l in lines], chunksize=2)
    for i, (out, x) in enumerate(it):
        sc = scenes[i]
        assert out['id'] == sc['id']
        if i % 50 == 0:
            assert mem_ok(), 'MemAvailable below 10.5 GiB'
            assert disk_ok(), 'free disk below 20.5 GB'
        W = np.concatenate([windows(x), np.zeros((1, C.WIN, 8), np.float32)])
        emb = enc.mic_emb(sc['mics_rel'])
        embs, clss = [], []
        for b in range(0, len(W), BATCH):
            e, c = enc.run(W[b:b + BATCH], emb)
            embs.append(e)
            clss.append(c)
        e = np.concatenate(embs)
        assert len(e) == Ks[i] + 1 and np.isfinite(e).all() and np.abs(e).max() < 6e4
        E[offs[i]:offs[i + 1]] = e.astype(np.float16)
        Q[offs[i]:offs[i + 1]] = np.concatenate(clss)
        index[sc['id']] = dict(offset=offs[i], K=Ks[i], gains=out['gains'], peak=out['peak'])
        if want_mrir:
            for j, h in enumerate(out['mrir']):
                mr_keys.append(f'{sc["id"]}/{j}')
                mr.append(h)
        if i % 100 == 0:
            print(f'{time.strftime("%H:%M:%S")} {i}/{len(scenes)} {time.time() - t0:.0f}s', flush=True)
    pool.close()
    E.flush()
    Q.flush()
    del E, Q
    (C.OUT / f'data/index-{tag}.json').write_text(json.dumps(index))
    if want_mrir:
        scale = np.array([float(np.max(np.abs(h))) for h in mr], np.float32)
        np.savez(C.OUT / f'data/mrir-{tag}.npz', keys=np.array(mr_keys), lens=np.array([len(h) for h in mr]), scale=scale,
                 data=np.concatenate([h / s for h, s in zip(mr, scale)]).astype(np.float16) if mr else np.zeros(0, np.float16))
    rec = dict(split=a.split, tag=tag, scenes=len(scenes), windows=total, seconds=time.time() - t0, backend=enc.backend,
               state_digest=enc.digest, state_digest_trackb=enc.digest_ref,
               emb_sha256=hashlib.sha256((C.OUT / f'data/emb-{tag}.npy').read_bytes()).hexdigest())
    (C.OUT / f'data/render-{tag}.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


def _render_star(args):
    return render(*args)


if __name__ == '__main__':
    main()
