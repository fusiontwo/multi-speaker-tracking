"""P15 stage gates (user directive 2026-12-02 18:49): root cause of the PhaseCoder-1.5M training failure.
Diagnostics only; synthetic data only (RSL2019 / LOCATA are never read). Small JSON results in
.artifacts/outputs/phasecoder-1p5m-retrain-20261202/gates/. No checkpoints are written by gates 1-3.

  gate1   architecture / layout / loss / gradient checks (CPU) + released 6M on the synthetic validation set, both layouts
  gate2   data checks (features vs official function, amplitudes, no-source labels, train/val separation) (CPU)
  gate3   tiny-set overfitting with controls (GPU, both leases, short holds)
"""
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'recipes'))
import phasecoder_1p5m_retrain_20261202 as R      # noqa: E402
import phasecoder_trackb_20261130 as tb           # noqa: E402

G = R.OUT / 'gates'
PRISTINE_MODEL = tb.PRISTINE / 'phasecoder_jax/phasecoder_model.py'


def save(name, doc):
    G.mkdir(parents=True, exist_ok=True)
    doc['kst'] = R.now_kst()
    R.write_json(G / name, doc)
    print('wrote', G / name, flush=True)


def val_window():
    w = R.Window()
    w.shards = {0: R.load_shard(R.VALBANK)}
    w.keys, w.counts = [0], [len(w.shards[0]['length'])]
    return w


# ------------------------------------------------------------------------------------------------ gate 1
def layout_index_test():
    """Feed index tensors through the pristine lines 224-249 (verbatim ops) and read which channel's features and which
    microphone's embedding meet in each patch token."""
    import jax.numpy as jnp
    import numpy as np
    src = PRISTINE_MODEL.read_text().splitlines()
    cited = {n: src[n - 1].strip() for n in (224, 225, 226, 230, 231, 233, 235, 237, 249)}
    F = 33
    out = {}
    for C in range(3, 9):
        # features: channel c carries the value c in every bin (mags and phases), shape (1, F, 129, 2C)
        mags = np.broadcast_to(np.arange(C, dtype=np.float32), (1, F, 129, C))
        x = jnp.asarray(np.concatenate([mags, mags], axis=3))
        mpe = jnp.asarray(np.broadcast_to(np.arange(C, dtype=np.float32)[None, :, None], (1, C, 256)))
        # pristine lines 224-237 (verbatim operations)
        m = mpe[:, :C, :]
        m_rep = jnp.repeat(m, F, axis=1)
        m_tile = jnp.tile(m, (1, F, 1))
        a, b = jnp.split(x, 2, axis=3)
        x2 = jnp.concatenate([a, b], axis=2)
        x2 = jnp.transpose(x2, (0, 1, 3, 2))
        x2 = jnp.reshape(x2, (1, F * C, -1))
        chan = np.asarray(x2[0, :, 0]).astype(int)            # channel whose features form patch p
        mic_rep = np.asarray(m_rep[0, :, 0]).astype(int)      # microphone embedding added to patch p (release)
        mic_tile = np.asarray(m_tile[0, :, 0]).astype(int)
        p = np.arange(F * C)
        assert np.array_equal(chan, p % C)                      # patch p = frame p // C, channel p % C
        assert np.array_equal(mic_rep, p // F)
        out[str(C)] = dict(patches=int(F * C), matched_release=int(np.sum(chan == mic_rep)),
                           matched_release_percent=float(100 * np.mean(chan == mic_rep)),
                           matched_tile=int(np.sum(chan == mic_tile)),
                           first_12_patches=dict(channel=chan[:12].tolist(), mic_embedding_release=mic_rep[:12].tolist(),
                                                 mic_embedding_tile=mic_tile[:12].tolist()))
    return dict(cited_pristine_lines={f'phasecoder_model.py:{k}': v for k, v in cited.items()},
                pristine_sha256=tb.sha256(PRISTINE_MODEL), per_C=out,
                reading=('Patch p = f*C + c (frame-major, lines 230-237) carries the features of channel p mod C; the release '
                         'adds the embedding of microphone floor(p / 33) (jnp.repeat, lines 225-226, 249), so the embedding '
                         'matches the channel only on the matched_release patches and the mapping changes with C. jnp.tile '
                         'adds microphone p mod C to every patch, i.e. the geometrically consistent pairing.'))


def cmd_gate1():
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax import nnx
    res = dict(backend=jax.default_backend())
    res['layout_index_test'] = layout_index_test()
    # architecture comparison
    arch = {}
    for name, cfg in (('Small_1p5M', R.SMALL), ('Medium_6M', R.MEDIUM)):
        hp, gd, params, rest, ut = R.build(cfg)
        groups = {}
        for path, v in jax.tree_util.tree_flatten_with_path(params)[0]:
            top = jax.tree_util.keystr(path[:1]) if not str(path[0]).startswith("['transformer_block_list']") else \
                jax.tree_util.keystr(path[:2])
            groups[top] = groups.get(top, 0) + int(np.prod(np.shape(v)))
        attn = params['transformer_block_list'][0]['attention']
        arch[name] = dict(config=cfg, parameters=int(sum(groups.values())), by_module=groups,
                          qkv_features=int(np.shape(attn['query']['kernel'])[-1] * np.shape(attn['query']['kernel'])[-2])
                          if np.ndim(attn['query']['kernel']) == 3 else int(np.shape(attn['query']['kernel'])[-1]),
                          query_kernel_shape=list(np.shape(attn['query']['kernel'])),
                          non_trainable=[jax.tree_util.keystr(p) + str(list(np.shape(v)))
                                         for p, v in jax.tree_util.tree_flatten_with_path(rest)[0]])
    res['architecture'] = arch
    # shapes, NaN, loss, gradients and one optimizer step on synthetic validation-bank batches (C = 3..8)
    hp, gd, params, rest, ut = R.build(R.SMALL)
    fns = R.make_fns(gd, rest, hp, ut)
    tx = optax.adamw(1e-4, **R.CFG['adamw'])
    st = tx.init(params)
    win = val_window()
    pool = R.load_pool(R.val_pool_files(40))
    rng = np.random.default_rng(11)
    per_c, grads_sum = {}, None
    for C in range(3, 9):
        b = R.assemble(rng, C, 16, win, pool, None)
        bd = R.to_device(b)
        feats = fns['features'](bd)
        model = nnx.merge(gd, params, rest)
        az, di, el, emb = R.forward_logits(model, feats, bd['mpe'])
        loss, g = fns['grad_step'](params, bd)
        # loss reduction check: mean over the batch of CE_az + CE_el + 0.5 CE_di at the integer labels
        lsm = lambda z: z - jax.scipy.special.logsumexp(z, axis=1, keepdims=True)
        lab = b['lab']
        manual = float(np.mean(-np.asarray(lsm(az))[np.arange(16), lab[:, 0]] - np.asarray(lsm(el))[np.arange(16), lab[:, 1]]
                               - 0.5 * np.asarray(lsm(di))[np.arange(16), lab[:, 2]]))
        per_c[str(C)] = dict(features_shape=list(feats.shape), tokens=int(33 * C + 1), logits_shapes=[list(az.shape), list(el.shape), list(di.shape)],
                             embedding_shape=list(emb.shape), finite=bool(all(np.isfinite(np.asarray(t)).all() for t in (feats, az, el, di, emb))),
                             loss=float(loss), manual_loss=manual, loss_matches=abs(float(loss) - manual) < 1e-4,
                             label_ranges=[int(lab[:, k].min()) for k in range(3)] + [int(lab[:, k].max()) for k in range(3)],
                             no_source_iff_dropped=bool(np.array_equal(lab[:, 0] == R.NO_AZ, b['keep_s'] == 0)))
        grads_sum = g if grads_sum is None else jax.tree_util.tree_map(lambda a, c: a + c, grads_sum, g)
    res['per_C'] = per_c
    gn = {jax.tree_util.keystr(p): float(jnp.linalg.norm(v)) for p, v in jax.tree_util.tree_flatten_with_path(grads_sum)[0]}
    upd, st2 = tx.update(grads_sum, st, params)
    new = optax.apply_updates(params, upd)
    ch = {jax.tree_util.keystr(p): float(jnp.max(jnp.abs(a - b))) for (p, a), (_, b) in
          zip(jax.tree_util.tree_flatten_with_path(new)[0], jax.tree_util.tree_flatten_with_path(params)[0])}
    res['gradients'] = dict(leaves=len(gn), zero_gradient_leaves=[k for k, v in gn.items() if v == 0.0],
                            nonfinite=[k for k, v in gn.items() if not np.isfinite(v)], norms=gn,
                            unchanged_after_one_step=[k for k, v in ch.items() if v == 0.0])
    # released 6M on the fixed synthetic validation set, release layout (repeat) vs consistent layout (tile)
    checkpoint_utils, model_hparams, phasecoder_model, utils = R.import_official()
    official = checkpoint_utils.load_model(checkpoint_path=tb.CKPT, hparams=model_hparams.HParams())
    g6, p6, r6 = nnx.split(official, nnx.Param, ...)
    f6 = R.make_fns(g6, r6, model_hparams.HParams(), utils)
    vs, wave_sha = R.build_val(f6, None)
    res['released_6M_synthetic_by_layout'] = dict(val_wave_sha256=wave_sha)
    for layout in ('repeat', 'tile'):
        R.MIC_LAYOUT = layout
        f6 = R.make_fns(g6, r6, model_hparams.HParams(), utils)
        v = R.run_val(f6, p6, vs)['clean']
        res['released_6M_synthetic_by_layout'][layout] = dict(
            az_mae=v['az_mae37'], az_acc10=v['az_acc10_37'],
            by_C={C: dict(az_mae=r['az_mae37'], az_acc10=r['az_acc10_37'], el_mae=r['el_mae'], di_mae=r['di_mae'])
                  for C, r in v['by_mics'].items()})
        print('6M', layout, round(v['az_mae37'], 2), round(v['az_acc10_37'], 2),
              {C: (round(r['az_mae37'], 1), round(r['az_acc10_37'], 1)) for C, r in v['by_mics'].items()}, flush=True)
    R.MIC_LAYOUT = 'repeat'
    save('gate1.json', res)
    lt = res['layout_index_test']['per_C']
    print('layout matched (release) per C:', {C: v['matched_release_percent'] for C, v in lt.items()})
    print('params', {k: v['parameters'] for k, v in arch.items()}, 'zero-grad leaves', res['gradients']['zero_gradient_leaves'],
          'unchanged', res['gradients']['unchanged_after_one_step'], 'loss ok', all(v['loss_matches'] for v in per_c.values()),
          'finite', all(v['finite'] for v in per_c.values()))


# ------------------------------------------------------------------------------------------------ gate 2
def ring_window(n=8):
    shards = sorted(R.RING.glob('shard-*.npz'))[:n]
    w = R.Window()
    w.shards = {int(q.stem.split('-')[1]): R.load_shard(q) for q in shards}
    w.keys = sorted(w.shards)
    w.counts = [len(w.shards[k]['length']) for k in w.keys]
    return w


def cmd_gate2():
    import jax.numpy as jnp
    import numpy as np
    from scipy.signal import fftconvolve, stft as sp_stft
    res = {}
    checkpoint_utils, model_hparams, phasecoder_model, utils = R.import_official()
    hp, gd, params, rest, ut = R.build(R.SMALL)
    fns = R.make_fns(gd, rest, hp, ut)
    win = ring_window()
    pool = R.load_pool(R.train_pool_files(3, 400))
    esc = R.load_esc({1, 2, 3, 4})
    rng = np.random.default_rng(21)
    # (a) features of our pipeline vs the official function on an independently rendered waveform (scipy, float64)
    b = R.assemble(rng, 6, 8, win, pool, None)
    ours = np.asarray(fns['features'](R.to_device(b)))
    y = np.stack([np.stack([fftconvolve(b['spc'][i].astype(np.float64), b['rir'][i, c].astype(np.float64))[R.LH - 1:R.LH - 1 + R.FRAME]
                            for c in range(6)], axis=1) for i in range(8)]) * b['keep_s'][:, None, None]
    off = np.asarray(utils.get_mag_phase_features(jnp.asarray(y.astype(np.float32)), hparams=model_hparams.HParams()))
    f_, t_, Z = sp_stft(np.moveaxis(y, 1, -1), nperseg=256, noverlap=128, nfft=256)          # scipy reference, same defaults
    mag_sp = np.abs(np.moveaxis(Z, (1, 2, 3), (3, 2, 1)))                                     # (B, frames, bins, C)
    C6 = 6
    dmag = np.abs(ours[..., :C6] - off[..., :C6])
    dph = np.abs((ours[..., C6:] - off[..., C6:] + np.pi) % (2 * np.pi) - np.pi)          # wrap-aware
    sig = off[..., :C6] > 1e-4 * off[..., :C6].max()                                        # bins with energy
    res['a_features'] = dict(shape=list(ours.shape), magnitude_max_abs_diff=float(dmag.max()),
                             magnitude_max_rel_diff=float(dmag.max() / off[..., :C6].max()),
                             phase_wrapped_max_abs_diff_bins_with_energy=float(dph[sig].max()),
                             phase_wrapped_median_abs_diff_all=float(np.median(dph)),
                             mag_max_rel_diff_official_vs_scipy_stft=float(np.max(np.abs(off[..., :6] - mag_sp)) / float(np.max(mag_sp))),
                             frames=int(ours.shape[1]), bins=int(ours.shape[2]),
                             mag_range=[float(off[..., :6].min()), float(off[..., :6].max())],
                             phase_range=[float(off[..., 6:].min()), float(off[..., 6:].max())])
    # (b) amplitudes and clipping on 4 x 512 training examples (clean) and 4 x 512 (noisy)
    amp = {}
    for name, e in (('clean', None), ('noisy', esc)):
        rms, peak, clip = [], [], 0
        for k in range(4):
            bb = R.assemble(rng, int(rng.integers(3, 9)), 512, win, pool, e)
            w = np.asarray(fns['wave'](R.to_device(bb)))
            keep = bb['keep_s'] > 0
            r = np.sqrt(np.mean(w ** 2, axis=(1, 2)))[keep]
            rms += list(20 * np.log10(r + 1e-12))
            peak += list(np.max(np.abs(w), axis=(1, 2))[keep])
            clip += int(np.sum(np.abs(w) >= 1.0))
        q = lambda v: {p: float(np.percentile(v, p)) for p in (1, 10, 50, 90, 99)}
        amp[name] = dict(examples=len(rms), rms_dbfs_percentiles=q(rms), peak_percentiles=q(peak),
                         clipped_samples=clip, frac_examples_peak_ge_1=float(np.mean(np.array(peak) >= 1.0)))
    res['b_amplitude'] = amp
    # (c) no-source labels exactly on dropped examples (20 x 512)
    bad, drops, n = 0, 0, 0
    for k in range(20):
        bb = R.assemble(rng, 4, 512, win, pool, None)
        bad += int(np.sum((bb['lab'][:, 0] == R.NO_AZ) != (bb['keep_s'] == 0)))
        bad += int(np.sum((bb['lab'][:, 1] == R.NO_EL) & (bb['keep_s'] > 0)) + np.sum((bb['lab'][:, 2] == R.NO_DI) & (bb['keep_s'] > 0)))
        drops += int(np.sum(bb['keep_s'] == 0))
        n += 512
    res['c_no_source'] = dict(examples=n, dropped=drops, dropped_rate=drops / n, label_mismatches=bad)
    # (d) train / validation separation
    val = R.load_shard(R.VALBANK)
    tr_rooms = [R.load_shard(q) for q in sorted(R.RING.glob('shard-*.npz'))]
    vkeys = {tuple(np.round(val['dims'][i], 6)) + tuple(np.round(val['mics'][i].ravel(), 6)) for i in range(len(val['length']))}
    tkeys = {tuple(np.round(z['dims'][i], 6)) + tuple(np.round(z['mics'][i].ravel(), 6)) for z in tr_rooms for i in range(len(z['length']))}
    spk = lambda files: {f.parts[-3] for f in files}
    tr_spk, va_spk = spk(R.libri_files('train-clean-100')), spk(R.val_pool_files())
    with np.load(R.ESC_NPZ) as z:
        fold, names = z['fold'], z['filename']
    res['d_separation'] = dict(
        room_seeds=dict(train=R.SEED_TRAIN, val=R.SEED_VAL), val_rooms=len(vkeys), train_rooms_on_disk_checked=len(tkeys),
        identical_room_array_configs=len(vkeys & tkeys), speakers_train=len(tr_spk), speakers_val=len(va_spk),
        speaker_overlap=len(tr_spk & va_spk), esc_train_folds=[1, 2, 3, 4], esc_val_fold=5,
        esc_clip_overlap=len(set(names[fold != 5]) & set(names[fold == 5])))
    save('gate2.json', res)
    print(json.dumps(res, indent=1)[:3000])


# ------------------------------------------------------------------------------------------------ gate 3
def tiny_set(C=4, n_snip=16, seed=3):
    """One shoebox room (6 x 5 x 3 m, RT60 0.2 s), ONE fixed C-microphone circular array (radius 4.5 cm, centre
    (3, 2.5, 1.5)), 36 azimuths on the 10-degree grid x 2 distances (1.0, 1.5 m), elevation 0; the SAME n_snip speech
    snippets (train-clean-100, highest-energy 250 ms of n_snip utterances) at every position, so speech content carries
    no direction information. No noise, no dropout. Returns host arrays (held in memory only)."""
    import numpy as np
    import pyroomacoustics as pra
    dims = np.array([6.0, 5.0, 3.0])
    centre = np.array([3.0, 2.5, 1.5])
    ang = 2 * np.pi * np.arange(C) / C + 0.3
    mics = centre + 0.045 * np.stack([np.cos(ang), np.sin(ang), np.zeros(C)], axis=1)
    e_abs, order = pra.inverse_sabine(0.2, dims)
    pos, labs, rirs = [], [], []
    az_g, el_g, di_g = R.grids()
    for d in (1.0, 1.5):
        for k in range(36):
            phi = np.radians(-180.0 + 10.0 * k)
            src = centre + d * np.array([np.cos(phi), np.sin(phi), 0.0])
            room = pra.ShoeBox(dims, fs=R.FS, materials=pra.Material(e_abs), max_order=order)
            room.add_source(src)
            room.add_microphone_array(mics.T)
            room.compute_rir()
            L = min(max(len(room.rir[m][0]) for m in range(C)), R.LH)
            h = np.zeros((C, R.LH), np.float32)
            for m in range(C):
                r = np.asarray(room.rir[m][0])[:L]
                h[m, :len(r)] = r
            rirs.append(h)
            rel = src - mics.mean(axis=0)
            az = np.degrees(np.arctan2(rel[1], rel[0]))
            el = np.degrees(np.arctan2(rel[2], np.hypot(rel[0], rel[1])))
            labs.append((int(np.abs(az_g - az).argmin()), int(np.abs(el_g - el).argmin()), int(np.abs(di_g - d).argmin())))
            pos.append((az, el, d))
    files = R.train_pool_files(7, 64)
    pool = R.load_pool(files)
    rng = np.random.default_rng(seed)
    snips = []
    for u in pool[:n_snip]:
        e = np.convolve(u.astype(np.float64) ** 2, np.ones(R.FRAME), 'valid')
        o = int(np.argmax(e[R.LH:])) + R.LH if len(e) > R.LH else int(np.argmax(e))
        ctx = np.zeros(R.CTX, np.float32)
        seg = u[max(0, o - R.LH + 1):o + R.FRAME].astype(np.float32) / 32768.0
        ctx[R.CTX - len(seg):] = seg
        snips.append(ctx)
    return dict(mics=mics, rirs=np.array(rirs), labs=np.array(labs, np.int32), pos=np.array(pos), snips=np.array(snips),
                rt60=0.2, order=int(order))


def render_tiny(fns, T):
    import jax.numpy as jnp
    import numpy as np
    waves, labs, truth = [], [], []
    for p in range(len(T['rirs'])):
        spc = jnp.asarray(T['snips'])
        rir = jnp.asarray(np.broadcast_to(T['rirs'][p], (len(T['snips']),) + T['rirs'][p].shape).astype(np.float16))
        waves.append(np.asarray(fns['render'](spc, rir)))
        labs += [T['labs'][p]] * len(T['snips'])
        truth += [T['pos'][p]] * len(T['snips'])
    return np.concatenate(waves).astype(np.float32), np.array(labs, np.int32), np.array(truth)


def forward_trace(model, x, mpe):
    """forward_logits with intermediate norms (token RMS after projection, after embeddings, after each block; CLS)."""
    import jax.numpy as jnp
    from flax import nnx
    B, F, C = x.shape[0], x.shape[1], x.shape[3] // 2
    m = mpe[:, :C, :]
    m = jnp.repeat(m, F, axis=1) if R.MIC_LAYOUT == 'repeat' else jnp.tile(m, (1, F, 1))
    a, b = jnp.split(x, 2, axis=3)
    h = jnp.reshape(jnp.transpose(jnp.concatenate([a, b], axis=2), (0, 1, 3, 2)), (B, F * C, -1))
    rms = lambda t: jnp.sqrt(jnp.mean(t ** 2))
    tr = dict(input_mag_rms=rms(a), input_phase_rms=rms(b))
    h = model.proj_layer(h)
    tr['after_proj'] = rms(h)
    h = jnp.concatenate([jnp.broadcast_to(model.cls_tokens.value, (B, 1, h.shape[-1])), h], axis=1)
    tr['mic_embedding'] = rms(m)
    h = h.at[:, 1:, :].add(m)
    h = model.sin_embedding_layer_frames(h, C, F * C + 1)
    h = model.sin_embeddings(h)
    tr['after_positional'] = rms(h)
    for i, blk in enumerate(model.transformer_block_list):
        h = blk(h)
        tr[f'after_block{i}'] = rms(h)
        tr[f'block{i}_token_spread'] = jnp.mean(jnp.std(h[:, 1:, :], axis=1))
    z = nnx.relu(model.dense_2(nnx.relu(model.dense_1(h[:, 0]))))
    tr['cls_embedding'] = rms(z)
    tr['cls_embedding_spread_over_batch'] = jnp.mean(jnp.std(z, axis=0))
    return tr


def train_tiny(arch, waves, mpe, labs, steps, weights=(1.0, 1.0, 0.5), lr=1e-4, warmup=200, seed=0, batch=128,
               log_every=250, drop_frac=0.0, tag='', test=None):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax import nnx
    hp, gd, params, rest, ut = R.build(arch, seed=seed)
    sched = optax.join_schedules([optax.linear_schedule(0.0, lr, warmup), optax.constant_schedule(lr)], [warmup])
    tx = optax.adamw(sched, **R.CFG['adamw'])
    st = tx.init(params)
    W = jnp.asarray(waves)
    Mp = jnp.asarray(np.broadcast_to(mpe, (batch,) + mpe.shape).astype(np.float32))
    Lb = jnp.asarray(labs)
    w3 = jnp.asarray(weights, jnp.float32)

    def loss_fn(params, w, lab):
        model = nnx.merge(gd, params, rest)
        x = ut.get_mag_phase_features(w, hparams=hp)
        az, di, el, _ = R.forward_logits(model, x, Mp[:w.shape[0]])
        ce = lambda lg, t: -jnp.take_along_axis(jax.nn.log_softmax(lg), t[:, None], axis=1)[:, 0]
        parts = jnp.stack([ce(az, lab[:, 0]), ce(el, lab[:, 1]), ce(di, lab[:, 2])], axis=1)
        return jnp.mean(parts @ w3), jnp.mean(parts, axis=0)

    @jax.jit
    def step(params, st, idx, drop):
        w = W[idx] * (1.0 - drop)[:, None, None]
        lab = jnp.where(drop[:, None] > 0, jnp.array([R.NO_AZ, R.NO_EL, R.NO_DI]), Lb[idx])
        (loss, parts), g = jax.value_and_grad(loss_fn, has_aux=True)(params, w, lab)
        upd, st = tx.update(g, st, params)
        return optax.apply_updates(params, upd), st, loss, parts, g

    @jax.jit
    def predict(params, w):
        model = nnx.merge(gd, params, rest)
        x = ut.get_mag_phase_features(w, hparams=hp)
        az, di, el, _ = R.forward_logits(model, x, Mp[:w.shape[0]])
        return jnp.argmax(az, 1), jnp.argmax(az[:, :R.NO_AZ], 1)

    @jax.jit
    def trace(params, w):
        model = nnx.merge(gd, params, rest)
        return forward_trace(model, ut.get_mag_phase_features(w, hparams=hp), Mp[:w.shape[0]])

    def evaluate(params, Wx=None, lx=None):
        Wx = W if Wx is None else Wx
        lx = labs if lx is None else lx
        a38, a37 = [], []
        for i in range(0, len(lx), batch):
            r = predict(params, Wx[i:i + batch])
            a38.append(np.asarray(r[0]))
            a37.append(np.asarray(r[1]))
        a38, a37 = np.concatenate(a38), np.concatenate(a37)
        az_g = R.grids()[0]
        err = np.abs((az_g[a37] - az_g[lx[:, 0]] + 180) % 360 - 180)
        return dict(acc_exact_class=float(np.mean(a38 == lx[:, 0])), az_mae=float(err.mean()), acc10=float(100 * np.mean(err <= 10)),
                    classes_predicted=int(len(np.unique(a37))))

    rng = np.random.default_rng(seed + 100)
    hist, t0 = [], time.time()
    for k in range(steps + 1):
        if k % log_every == 0 or k == steps:
            e = evaluate(params)
            row = dict(step=k, **e, seconds=round(time.time() - t0, 1))
            if test is not None:
                row['heldout'] = evaluate(params, jnp.asarray(test[0]), test[1])
            if k in (0, steps // 2, steps):
                tr = trace(params, W[:batch])
                row['trace'] = {n: float(v) for n, v in tr.items()}
            hist.append(row)
            print(tag, row['step'], 'acc', round(e['acc_exact_class'], 3), 'mae', round(e['az_mae'], 2), 'classes', e['classes_predicted'],
                  'loss', (round(float(loss), 4) if k else None),
                  ('heldout acc %.3f mae %.2f' % (row['heldout']['acc_exact_class'], row['heldout']['az_mae'])) if test is not None else '',
                  flush=True)
        if k == steps:
            break
        idx = jnp.asarray(rng.integers(0, len(waves), batch))
        drop = jnp.asarray((rng.random(batch) < drop_frac).astype(np.float32))
        params, st, loss, parts, g = step(params, st, idx, drop)
        if k in (0, 100, steps // 2, steps - 1):
            gn = {}
            for pth, v in jax.tree_util.tree_flatten_with_path(g)[0]:
                key = jax.tree_util.keystr(pth[:2] if 'transformer_block_list' in str(pth[0]) else pth[:1])
                gn[key] = gn.get(key, 0.0) + float(jnp.sum(v ** 2))
            hist.append(dict(step=k, grad_norm_by_module={a: b ** 0.5 for a, b in gn.items()}, loss_parts=[float(x) for x in parts]))
    return params, hist, (gd, rest, hp, ut, predict, evaluate, Mp)


def cmd_gate3():
    import jax
    import jax.numpy as jnp
    import numpy as np
    jax.config.update('jax_compilation_cache_dir', str(R.OUT / 'jax-cache'))
    which = sys.argv[2].split(',') if len(sys.argv) > 2 else ['A', 'B', 'C', 'D']
    steps = int(os.environ.get('P15_TINY_STEPS', '3000'))
    T = tiny_set(C=4)
    hp, gd, params, rest, ut = R.build(R.SMALL)
    fns = R.make_fns(gd, rest, hp, ut)
    waves, labs, truth = render_tiny(fns, T)
    mpe = R.mpe_batch((T['mics'] - T['mics'].mean(0))[None])[0].astype(np.float32)
    oname = os.environ.get('P15_GATE3_OUT', 'gate3.json')
    out = json.loads((G / oname).read_text()) if (G / oname).exists() else {}
    out['tiny_set'] = dict(examples=int(len(waves)), C=4, positions=int(len(T['rirs'])), snippets_per_position=int(len(T['snips'])),
                           rt60_target=T['rt60'], image_order=T['order'], array='circle r = 4.5 cm', classes=int(len(np.unique(labs[:, 0]))),
                           wave_rms_dbfs=float(20 * np.log10(np.sqrt(np.mean(waves ** 2)))), chance_acc=1.0 / 36)
    runs = out.setdefault('runs', {})
    if 'A' in which:      # 1.5M, registered loss weights, release layout
        _, h, _ = train_tiny(R.SMALL, waves, mpe, labs, steps, tag='A_1p5M_full_loss')
        runs['A_1p5M_full_loss_repeat'] = h
    if 'B' in which:      # 6M architecture from scratch, same data
        _, h, _ = train_tiny(R.MEDIUM, waves, mpe, labs, steps, tag='B_6M_scratch')
        runs['B_6M_arch_scratch_full_loss_repeat'] = h
    if 'C' in which:      # diagnostic control: azimuth-only loss
        _, h, _ = train_tiny(R.SMALL, waves, mpe, labs, steps, weights=(1.0, 0.0, 0.0), tag='C_1p5M_az_only')
        runs['C_1p5M_azimuth_only_loss_DIAGNOSTIC'] = h
    if 'D' in which:      # negative control: every channel replaced by channel 0 (no spatial information)
        w0 = np.repeat(waves[:, :, :1], waves.shape[2], axis=2)
        _, h, _ = train_tiny(R.SMALL, w0, mpe, labs, steps, tag='D_neg_identical_channels')
        runs['D_1p5M_NEGATIVE_CONTROL_identical_channels'] = h
    if 'E' in which:      # full loss with 5 % no-source dropout examples added back
        _, h, _ = train_tiny(R.SMALL, waves, mpe, labs, steps, drop_frac=0.05, tag='E_1p5M_full_loss_dropout')
        runs['E_1p5M_full_loss_with_5pct_no_source'] = h
    out['steps'] = steps
    out['peak_gpu_bytes'] = (jax.devices()[0].memory_stats() or {}).get('peak_bytes_in_use')
    save(oname, out)


# ------------------------------------------------------------------------------------------------ gate 4
def wilson(k, n, z=1.96):
    import math
    if n == 0:
        return (None, None)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    r = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def eval_gate4(fns, params, vs, permute=False):
    """Clean synthetic validation (64 unseen rooms, dev-clean speakers, C = 3..8): Acc@10 with a Wilson CI, predicted-class
    histogram; permute=True feeds the microphone coordinates in a shuffled order WITHOUT shuffling the channels."""
    import jax.numpy as jnp
    import numpy as np
    az_g = R.grids()[0]
    hits, n, preds, per_c = 0, 0, [], {}
    rng = np.random.default_rng(77)
    for C, b in vs['clean'].items():
        mpe = b['mpe'].copy()
        if permute:
            for i in range(len(mpe)):
                perm = rng.permutation(C)
                while C > 1 and np.all(perm == np.arange(C)):
                    perm = rng.permutation(C)
                mpe[i] = mpe[i][perm]
        a37 = []
        for i in range(0, len(b['lab']), 128):
            r = fns['eval_wave'](params, jnp.asarray(b['wave'][i:i + 128]), jnp.asarray(mpe[i:i + 128]), jnp.asarray(b['lab'][i:i + 128]))
            a37.append(np.asarray(r[4]))
        a37 = np.concatenate(a37)
        src = b['lab'][:, 0] != R.NO_AZ
        err = np.abs((az_g[a37[src]] - b['truth'][src, 0] + 180) % 360 - 180)
        hits += int(np.sum(err <= 10))
        n += int(src.sum())
        preds.append(a37[src])
        per_c[C] = dict(acc10=float(100 * np.mean(err <= 10)), mae=float(err.mean()))
    preds = np.concatenate(preds)
    counts = np.bincount(preds, minlength=37)
    lo, hi = wilson(hits, n)
    return dict(acc10=100 * hits / n, acc10_ci95=[100 * lo, 100 * hi], n=n, per_C=per_c,
                classes_predicted=int(np.sum(counts > 0)), top_class_share=float(counts.max() / counts.sum()))


def cmd_gate4():
    """Small-scale generalisation (diagnostic stage gate, criterion registered in PROTOCOL.md before running).
    Training rooms: the ring shards still on disk (rooms never used for validation); validation: the fixed clean
    synthetic validation set (64 unseen rooms, unseen geometries, dev-clean speakers, C = 3..8)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    jax.config.update('jax_compilation_cache_dir', str(R.OUT / 'jax-cache'))
    name = sys.argv[2]
    cfg = json.loads(sys.argv[3])               # {"arch": "SMALL", "layout": "repeat", "steps": 6000, "lr": 1e-4, ...}
    R.MIC_LAYOUT = cfg.get('layout', 'repeat')
    arch = getattr(R, cfg.get('arch', 'SMALL'))
    steps, lr, warm = int(cfg['steps']), float(cfg.get('lr', 1e-4)), int(cfg.get('warmup', 2000))
    eval_every = int(cfg.get('eval_every', 1000))
    hp, gd, params, rest, ut = R.build(arch, seed=int(cfg.get('seed', 0)))
    fns = R.make_fns(gd, rest, hp, ut)                                    # registered 1 / 1 / 0.5 (validation uses it)
    w_first = cfg.get('w_first')                                          # curriculum: weights before 'switch'
    switch = int(cfg.get('switch', 0)) if w_first else 0
    fns_first = R.make_fns(gd, rest, hp, ut, loss_w=w_first) if w_first else fns
    win = ring_window(n=100)
    pool = R.load_pool(R.train_pool_files(11, int(cfg.get('pool', 1500))))
    vs, wave_sha = R.build_val(fns, None)
    sched = optax.join_schedules([optax.linear_schedule(0.0, lr, warm), optax.constant_schedule(lr)], [warm])
    tx = optax.adamw(sched, **R.CFG['adamw'])
    st = tx.init(params)

    @jax.jit
    def update(params, st, grads):
        upd, st = tx.update(grads, st, params)
        return optax.apply_updates(params, upd), st

    rng = np.random.default_rng([R.SEED_TRAIN, 4, int(cfg.get('seed', 0))])
    hist, t0 = [], time.time()
    for k in range(steps + 1):
        if k % eval_every == 0 or k == steps:
            e = eval_gate4(fns, params, vs)
            row = dict(step=k, seconds=round(time.time() - t0, 1), **e)
            if k == steps:
                row['permuted_coordinates'] = eval_gate4(fns, params, vs, permute=True)
            hist.append(row)
            print(name, k, 'acc10 %.2f ci [%.2f, %.2f]' % (e['acc10'], *e['acc10_ci95']), 'classes', e['classes_predicted'],
                  'top %.3f' % e['top_class_share'], ('perm acc10 %.2f' % row['permuted_coordinates']['acc10']) if k == steps else '',
                  flush=True)
        if k == steps:
            break
        grads, ls = None, 0.0
        for _ in range(R.CFG['accumulation']):
            mb = R.assemble(rng, int(rng.integers(3, 9)), R.CFG['micro_batch'], win, pool, None)
            loss, g = (fns_first if k < switch else fns)['grad_step'](params, R.to_device(mb))
            grads = g if grads is None else jax.tree_util.tree_map(lambda a, b: a + b, grads, g)
        grads = jax.tree_util.tree_map(lambda a: a / R.CFG['accumulation'], grads)
        params, st = update(params, st, grads)
    out = json.loads((G / 'gate4.json').read_text()) if (G / 'gate4.json').exists() else {}
    out.setdefault('runs', {})[name] = dict(config=cfg, val_wave_sha256=wave_sha, history=hist,
                                            peak_gpu_bytes=(jax.devices()[0].memory_stats() or {}).get('peak_bytes_in_use'),
                                            training_rooms=int(sum(win.counts) // 2))
    save('gate4.json', out)


def tiny_set_b(C=4, n_train=16, n_test=4, seed=5):
    """Leak-free tiny set (Gate 3b): same fixed 4-mic circle and 72 grid positions, ANECHOIC (image order 0), and a
    DIFFERENT random speech snippet for every example (train: 16 per position from a pool of 600 train-clean-100 snippets;
    held-out: 4 per position from a disjoint pool of 300 snippets of other utterances). Mono cues then carry no azimuth."""
    import numpy as np
    import pyroomacoustics as pra
    dims = np.array([6.0, 5.0, 3.0])
    centre = np.array([3.0, 2.5, 1.5])
    ang = 2 * np.pi * np.arange(C) / C + 0.3
    mics = centre + 0.045 * np.stack([np.cos(ang), np.sin(ang), np.zeros(C)], axis=1)
    az_g, el_g, di_g = R.grids()
    rirs, labs = [], []
    for d in (1.0, 1.5):
        for k in range(36):
            phi = np.radians(-180.0 + 10.0 * k)
            src = centre + d * np.array([np.cos(phi), np.sin(phi), 0.0])
            room = pra.ShoeBox(dims, fs=R.FS, max_order=0)
            room.add_source(src)
            room.add_microphone_array(mics.T)
            room.compute_rir()
            h = np.zeros((C, R.LH), np.float32)
            for m in range(C):
                r = np.asarray(room.rir[m][0])
                h[m, :len(r)] = r
            rirs.append(h)
            rel = src - mics.mean(axis=0)
            labs.append((int(np.abs(az_g - np.degrees(np.arctan2(rel[1], rel[0]))).argmin()),
                         int(np.abs(el_g - 0.0).argmin()), int(np.abs(di_g - d).argmin())))
    rng = np.random.default_rng(seed)
    files = R.train_pool_files(9, 900)
    pool = R.load_pool(files)

    def snip(u):
        o = int(rng.integers(0, len(u) - R.FRAME + 1))
        ctx = np.zeros(R.CTX, np.float32)
        seg = u[max(0, o - R.LH + 1):o + R.FRAME].astype(np.float32) / 32768.0
        ctx[R.CTX - len(seg):] = seg
        return ctx
    tr_pool = [snip(u) for u in pool[:600]]
    te_pool = [snip(u) for u in pool[600:900]]
    return dict(mics=mics, rirs=np.array(rirs), labs=np.array(labs, np.int32), tr_pool=tr_pool, te_pool=te_pool,
                n_train=n_train, n_test=n_test, rng=rng)


def render_b(fns, T, which):
    import jax.numpy as jnp
    import numpy as np
    pool, n = (T['tr_pool'], T['n_train']) if which == 'train' else (T['te_pool'], T['n_test'])
    waves, labs = [], []
    for p in range(len(T['rirs'])):
        idx = T['rng'].choice(len(pool), size=n, replace=False)
        spc = jnp.asarray(np.stack([pool[i] for i in idx]))
        rir = jnp.asarray(np.broadcast_to(T['rirs'][p], (n,) + T['rirs'][p].shape).astype(np.float16))
        waves.append(np.asarray(fns['render'](spc, rir)))
        labs += [T['labs'][p]] * n
    return np.concatenate(waves).astype(np.float32), np.array(labs, np.int32)


def cmd_gate3b():
    import jax
    import numpy as np
    which = sys.argv[2].split(',') if len(sys.argv) > 2 else ['A', 'D']
    steps = int(os.environ.get('P15_TINY_STEPS', '1500'))
    T = tiny_set_b()
    hp, gd, params, rest, ut = R.build(R.SMALL)
    fns = R.make_fns(gd, rest, hp, ut)
    wtr, ltr = render_b(fns, T, 'train')
    wte, lte = render_b(fns, T, 'test')
    mpe = R.mpe_batch((T['mics'] - T['mics'].mean(0))[None])[0].astype(np.float32)
    oname = os.environ.get('P15_GATE3_OUT', 'gate3b.json')
    out = json.loads((G / oname).read_text()) if (G / oname).exists() else {}
    out['tiny_set_b'] = dict(train_examples=int(len(wtr)), heldout_examples=int(len(wte)), C=4, anechoic=True,
                             positions=72, train_snippet_pool=600, heldout_snippet_pool=300, chance_exact=1.0 / 36)
    runs = out.setdefault('runs', {})
    if 'A' in which:
        _, h, _ = train_tiny(R.SMALL, wtr, mpe, ltr, steps, tag='3bA_1p5M', test=(wte, lte))
        runs['3bA_1p5M_full_loss_repeat'] = h
    if 'D' in which:
        _, h, _ = train_tiny(R.SMALL, np.repeat(wtr[:, :, :1], 4, axis=2), mpe, ltr, steps, tag='3bD_negative',
                             test=(np.repeat(wte[:, :, :1], 4, axis=2), lte))
        runs['3bD_1p5M_NEGATIVE_CONTROL_identical_channels'] = h
    if 'P' in which:      # channel shuffle per example (spatial features scrambled): a second negative control
        rngp = np.random.default_rng(9)
        sh = lambda w: np.stack([x[:, rngp.permutation(4)] for x in w])
        _, h, _ = train_tiny(R.SMALL, sh(wtr), mpe, ltr, steps, tag='3bP_shuffled_channels', test=(sh(wte), lte))
        runs['3bP_1p5M_NEGATIVE_CONTROL_channels_shuffled_per_example'] = h
    out['steps'] = steps
    save(oname, out)


def cmd_gate3c():
    """Gate 3c: ONE fixed 4-mic circle, anechoic, 72 grid positions, but a FRESH random snippet (random utterance of 800,
    random offset) for every training example -> no memorisation possible; held-out = the Gate-3b disjoint snippet pool.
    Arms (diagnostic): A 1.5M registered loss; M 6M architecture from scratch; S 1.5M with phase features given as
    (cos, sin) instead of angles is NOT run here (would change the official feature function)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax import nnx
    arg = sys.argv[2] if len(sys.argv) > 2 else 'A'
    steps = int(os.environ.get('P15_TINY_STEPS', '2000'))
    if arg.startswith('['):        # JSON list of arms: {"name", "arch": SMALL|MEDIUM, "lr", "steps", "w": [az, el, di]}
        arms = json.loads(arg)
    else:
        arms = [dict(name='3c' + a + ('_6M_arch_scratch' if a == 'M' else '_1p5M') + '_fixed_geometry_infinite_data',
                     arch='MEDIUM' if a == 'M' else 'SMALL', lr=1e-4, steps=steps, w=[1.0, 1.0, 0.5]) for a in arg.split(',')]
    T = tiny_set_b()
    hp0, gd0, params0, rest0, ut0 = R.build(R.SMALL)
    fns0 = R.make_fns(gd0, rest0, hp0, ut0)
    wte, lte = render_b(fns0, T, 'test')
    mpe = R.mpe_batch((T['mics'] - T['mics'].mean(0))[None])[0].astype(np.float32)
    pool = R.load_pool(R.train_pool_files(9, 800))           # the first 600 are the Gate-3b train utterances; never test ones
    RIR = jnp.asarray(T['rirs'].astype(np.float16))
    oname = os.environ.get('P15_GATE3_OUT', 'gate3c.json')
    out = json.loads((G / oname).read_text()) if (G / oname).exists() else {}
    runs = out.setdefault('runs', {})
    for armd in arms:
        arm, steps = armd['name'], int(armd.get('steps', steps))
        arch = getattr(R, armd.get('arch', 'SMALL'))
        lr = float(armd.get('lr', 1e-4))
        W3 = jnp.asarray(armd.get('w', [1.0, 1.0, 0.5]), jnp.float32)
        W3b = jnp.asarray(armd.get('w_after', armd.get('w', [1.0, 1.0, 0.5])), jnp.float32)   # curriculum: weights after switch
        switch = int(armd.get('switch', 10 ** 9))
        seed = int(armd.get('seed', 0))
        hp, gd, params, rest, ut = R.build(arch, seed=seed)
        fns = R.make_fns(gd, rest, hp, ut)
        sched = optax.join_schedules([optax.linear_schedule(0.0, lr, 200), optax.constant_schedule(lr)], [200])
        tx = optax.adamw(sched, **R.CFG['adamw'])
        st = tx.init(params)
        B = 128
        Mp = jnp.asarray(np.broadcast_to(mpe, (B,) + mpe.shape).astype(np.float32))
        Lab = jnp.asarray(T['labs'])

        def loss_fn(params, w, lab, wt):
            model = nnx.merge(gd, params, rest)
            az, di, el, _ = R.forward_logits(model, ut.get_mag_phase_features(w, hparams=hp), Mp)
            ce = lambda lg, t: -jnp.take_along_axis(jax.nn.log_softmax(lg), t[:, None], axis=1)[:, 0]
            return jnp.mean(wt[0] * ce(az, lab[:, 0]) + wt[1] * ce(el, lab[:, 1]) + wt[2] * ce(di, lab[:, 2]))

        @jax.jit
        def step(params, st, spc, pos, wt):
            w = fns['render'](spc, RIR[pos])
            loss, g = jax.value_and_grad(loss_fn)(params, w, Lab[pos], wt)
            upd, st = tx.update(g, st, params)
            return optax.apply_updates(params, upd), st, loss

        @jax.jit
        def predict(params, w):
            model = nnx.merge(gd, params, rest)
            az, di, el, _ = R.forward_logits(model, ut.get_mag_phase_features(w, hparams=hp), Mp[:w.shape[0]])
            return jnp.argmax(az, 1)

        rng = np.random.default_rng(123 + seed)
        az_g = R.grids()[0]
        hist, t0, losses = [], time.time(), []
        for k in range(steps + 1):
            if k % 250 == 0 or k == steps:
                pr = np.concatenate([np.asarray(predict(params, jnp.asarray(wte[i:i + B]))) for i in range(0, len(wte), B)])
                err = np.abs((az_g[np.minimum(pr, 36)] - az_g[lte[:, 0]] + 180) % 360 - 180)
                row = dict(step=k, heldout_acc_exact=float(np.mean(pr == lte[:, 0])), heldout_mae=float(err.mean()),
                           heldout_acc10=float(100 * np.mean(err <= 10)), classes=int(len(np.unique(pr))),
                           train_loss=float(np.mean(losses)) if losses else None, seconds=round(time.time() - t0, 1))
                hist.append(row)
                losses = []
                print(arm, k, json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in row.items()}), flush=True)
            if k == steps:
                break
            spc = np.zeros((B, R.CTX), np.float32)
            for i in range(B):
                u = pool[int(rng.integers(600))]
                o = int(rng.integers(0, len(u) - R.FRAME + 1))
                seg = u[max(0, o - R.LH + 1):o + R.FRAME].astype(np.float32) / 32768.0
                spc[i, R.CTX - len(seg):] = seg
            pos = jnp.asarray(rng.integers(0, len(T['rirs']), B))
            params, st, loss = step(params, st, jnp.asarray(spc), pos, W3 if k < switch else W3b)
            losses.append(float(loss))
        runs[arm] = dict(config=armd, history=hist)
        save(oname, out)
    out['steps'] = steps
    save(oname, out)


def _gate3d_microphones(rng, n, C, bank=None, geometry_rng=None, continuous=False):
    import numpy as np
    if continuous:
        angles = geometry_rng.uniform(0, 2 * np.pi, n)
        mic_angles = angles[:, None] + 2 * np.pi * np.arange(C)[None, :] / C
        return 0.045 * np.stack([np.cos(mic_angles), np.sin(mic_angles), np.zeros_like(mic_angles)], axis=-1)
    if bank is None:
        diam = rng.uniform(0.07, 0.18, n)
        u = rng.normal(size=(n, C, 3))
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        mics = u * (diam[:, None, None] / 2) * rng.uniform(0, 1, (n, C, 1)) ** (1 / 3)
        mics -= mics.mean(axis=1, keepdims=True)
    else:                                             # K fixed geometries (diversity diagnostic)
        picker = rng if geometry_rng is None else geometry_rng
        mics = bank[picker.integers(len(bank), size=n)]
    return mics


def _gate3d_source_scene(rng, mics, utts, grids, *, label_empty_context=False):
    import numpy as np
    az_g, el_g, di_g = grids
    n = len(mics)

    def ctx_of(u, rng):
        o = int(rng.integers(0, len(u) - R.FRAME + 1))
        x = np.zeros(R.CTX, np.float32)
        seg = u[max(0, o - R.LH + 1):o + R.FRAME].astype(np.float32) / 32768.0
        x[R.CTX - len(seg):] = seg
        return x

    az = rng.uniform(-180, 180, n)
    d = rng.uniform(1.0, 3.0, n)
    src = np.stack([d * np.cos(np.radians(az)), d * np.sin(np.radians(az)), np.zeros(n)], 1)
    # The sampled azimuth and range are relative to the array centroid (Appendix B).
    # Use that same frame for propagation when coordinates are given in room metres.
    relative_mics = mics - mics.mean(axis=1, keepdims=True)
    dist = np.linalg.norm(src[:, None, :] - relative_mics, axis=2)
    spc = np.stack([ctx_of(utts[int(rng.integers(len(utts)))], rng) for _ in range(n)])
    lab = np.stack([np.abs(az_g[None] - az[:, None]).argmin(1), np.full(n, int(np.abs(el_g).argmin())),
                    np.abs(di_g[None] - d[:, None]).argmin(1)], 1).astype(np.int32)
    if label_empty_context:
        silent = ~np.any(spc, axis=1)
        lab[silent] = (R.NO_AZ, R.NO_EL, R.NO_DI)
        az[silent] = np.nan
    return spc, dist.astype(np.float32), R.mpe_batch(mics).astype(np.float32), lab, az


def _gate3d_azimuth_metrics(pred, truth, grid):
    """Columns are the forced direction and the full argmax including no-source."""
    import numpy as np
    forced, full = pred.T
    emitted = full != R.NO_AZ
    assert np.array_equal(forced[emitted], full[emitted])
    error = np.abs((grid[forced] - truth + 180) % 360 - 180)
    hit = error <= 10
    return dict(n=len(truth), mae=float(error.mean()), hits10=int(hit.sum()), acc10=float(100 * hit.mean()),
                emitted=int(emitted.sum()), abstained=int((~emitted).sum()),
                emitted_mae=float(error[emitted].mean()) if emitted.any() else None,
                full_hits10=int((hit & emitted).sum()), full_acc10=float(100 * (hit & emitted).mean()))


def cmd_gate3d():
    """Gate 3d (diagnostic): anechoic, fixed C, a RANDOM array geometry for every example (C points i.i.d. in a ball of
    diameter U[7, 18] cm, as in training), source azimuth U[-180, 180), elevation 0, distance U[1, 3] m, fresh speech
    snippet per example. Exact free-field rendering in the frequency domain: X_m(f) = S(f) exp(-j 2 pi f d_m / c) / (4 pi d_m).
    Held-out: 512 examples with other geometries (own seed) and the disjoint Gate-3b snippet pool. Arms: layout x loss."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax import nnx
    arms = json.loads(sys.argv[2])
    C = int(os.environ.get('P15_3D_C', '4'))
    pool = R.load_pool(R.train_pool_files(9, 900))
    grids = R.grids()
    az_g = grids[0]
    f = jnp.fft.rfftfreq(R.NFFT, 1.0 / R.FS)

    def scene(rng, n, utts, bank=None, geometry_rng=None, continuous=False):
        mics = _gate3d_microphones(rng, n, C, bank, geometry_rng, continuous)
        return _gate3d_source_scene(rng, mics, utts, grids)

    @jax.jit
    def render(spc, dist):
        S = jnp.fft.rfft(spc, R.NFFT)                                          # (B, F)
        H = jnp.exp(-2j * jnp.pi * f[None, None, :] * (dist[:, :, None] / 343.0)) / (4 * jnp.pi * dist[:, :, None])
        y = jnp.fft.irfft(S[:, None, :] * H, R.NFFT)[:, :, R.LH - 1:R.LH - 1 + R.FRAME]
        return jnp.transpose(y, (0, 2, 1))

    rt = np.random.default_rng(999)
    random_mics = _gate3d_microphones(rt, 512, C)
    # A second geometry can replay the very same world sources and utterance offsets.
    from copy import deepcopy
    test_source_rng = deepcopy(rt)
    te = _gate3d_source_scene(rt, random_mics, pool[600:900], grids)
    wte = np.asarray(render(jnp.asarray(te[0]), jnp.asarray(te[1])))
    oname = os.environ.get('P15_GATE3_OUT', 'gate3d.json')
    out = json.loads((G / oname).read_text()) if (G / oname).exists() else {}
    runs = out.setdefault('runs', {})
    out['setup'] = dict(C=C, anechoic=True, geometry='random per example, ball diameter U[7,18] cm', heldout=512,
                        source='azimuth U[-180,180), elevation 0, distance U[1,3] m')
    for armd in arms:
        R.MIC_LAYOUT = armd.get('layout', 'repeat')
        steps, lr, B = int(armd.get('steps', 8000)), float(armd.get('lr', 1e-4)), 128
        W3 = jnp.asarray(armd.get('w', [1.0, 1.0, 0.5]), jnp.float32)
        ms = float(armd.get('mpe_scale', 1.0))           # DIAGNOSTIC: microphone-embedding amplitude factor (1 = official)
        K = int(armd.get('K', 0))
        continuous = armd.get('geom') == 'continuous_rotation'
        if continuous and (C != 4 or K or armd.get('curriculum')):
            raise ValueError('continuous_rotation uses a four-mic circle and independent angles per example')
        bank = None
        if armd.get('geom') == 'circle':                  # the Gate-3c array (4.5 cm circle) as the only geometry
            ang = 2 * np.pi * np.arange(C) / C + 0.3
            bank = (0.045 * np.stack([np.cos(ang), np.sin(ang), np.zeros(C)], axis=1))[None]
        elif armd.get('geom') == 'rotated_circle':
            # A nested bank varies orientation only. Every K has the same first array.
            angles = np.random.default_rng(4242).uniform(0, 2 * np.pi, K)
            angles[0] = 0.3
            mic_angles = angles[:, None] + 2 * np.pi * np.arange(C)[None, :] / C
            bank = 0.045 * np.stack([np.cos(mic_angles), np.sin(mic_angles),
                                     np.zeros_like(mic_angles)], axis=-1)
        elif K:
            rb = np.random.default_rng(4242)
            diam = rb.uniform(0.07, 0.18, K)
            u = rb.normal(size=(K, C, 3))
            u /= np.linalg.norm(u, axis=2, keepdims=True)
            bank = u * (diam[:, None, None] / 2) * rb.uniform(0, 1, (K, C, 1)) ** (1 / 3)
            bank -= bank.mean(axis=1, keepdims=True)
        hp, gd, params, rest, ut = R.build(getattr(R, armd.get('arch', 'SMALL')), seed=int(armd.get('seed', 0)))
        sched = optax.join_schedules([optax.linear_schedule(0.0, lr, 200), optax.constant_schedule(lr)], [200])
        tx = optax.adamw(sched, **R.CFG['adamw'])
        st = tx.init(params)

        def loss_fn(params, w, mpe, lab):
            model = nnx.merge(gd, params, rest)
            az, di, el, _ = R.forward_logits(model, ut.get_mag_phase_features(w, hparams=hp), mpe * ms)
            ce = lambda lg, t: -jnp.take_along_axis(jax.nn.log_softmax(lg), t[:, None], axis=1)[:, 0]
            return jnp.mean(W3[0] * ce(az, lab[:, 0]) + W3[1] * ce(el, lab[:, 1]) + W3[2] * ce(di, lab[:, 2]))

        @jax.jit
        def step(params, st, spc, dist, mpe, lab):
            w = render(spc, dist)
            loss, g = jax.value_and_grad(loss_fn)(params, w, mpe, lab)
            upd, st = tx.update(g, st, params)
            return optax.apply_updates(params, upd), st, loss

        @jax.jit
        def predict(params, w, mpe):
            model = nnx.merge(gd, params, rest)
            az, di, el, _ = R.forward_logits(model, ut.get_mag_phase_features(w, hparams=hp), mpe * ms)
            return jnp.argmax(az[:, :R.NO_AZ], 1)

        def heldout(params, permute=False):
            mpe = te[2].copy()
            if permute:
                rp = np.random.default_rng(5)
                for i in range(len(mpe)):
                    mpe[i] = mpe[i][np.roll(np.arange(C), 1 + int(rp.integers(C - 1)))]
            pr = np.concatenate([np.asarray(predict(params, jnp.asarray(wte[i:i + B]), jnp.asarray(mpe[i:i + B])))
                                 for i in range(0, 512, B)])
            err = np.abs((az_g[pr] - te[4] + 180) % 360 - 180)
            return dict(acc10=float(100 * np.mean(err <= 10)), mae=float(err.mean()), classes=int(len(np.unique(pr))))

        if continuous:
            dest = Path(os.environ.get('P15_CONTINUOUS_DIR', PKG / 'audit/phasecoder-continuous-rotation'))
            dest.mkdir(parents=True, exist_ok=True)
            if any((dest / name).exists() for name in ('result.json', 'final-params.npz', 'predictions.npz')):
                raise FileExistsError(f'Continuous rotation output already exists in {dest}')
            circ_mics = _gate3d_microphones(None, len(te[4]), C, geometry_rng=np.random.default_rng(17),
                                            continuous=True)
            circle = _gate3d_source_scene(deepcopy(test_source_rng), circ_mics, pool[600:900], grids)
            for i in (0, 3, 4):
                assert np.array_equal(circle[i], te[i])
            w_circle = np.asarray(render(jnp.asarray(circle[0]), jnp.asarray(circle[1])))
            # Match the legacy seed-5 cyclic derangement of coordinate rows for each example.
            rp = np.random.default_rng(5)
            shifts = rp.integers(1, C, len(te[4]))
            order = (np.arange(C)[None, :] - shifts[:, None]) % C
            cohorts = {'circle': (w_circle, circle[2]), 'arbitrary': (wte, te[2])}
            final_arrays = dict(truth_az=te[4], labels=te[3], circle_mics=circ_mics,
                                arbitrary_mics=random_mics, coordinate_order=order)

            @jax.jit
            def predict_both(params, wave, coords):
                model = nnx.merge(gd, params, rest)
                az, _, _, _ = R.forward_logits(model, ut.get_mag_phase_features(wave, hparams=hp), coords * ms)
                return jnp.stack((jnp.argmax(az[:, :R.NO_AZ], 1), jnp.argmax(az, 1)), axis=1)

            def continuous_eval(params, k):
                measurements = {}
                for cohort, (wave, coords) in cohorts.items():
                    for deranged in ((False, True) if k in (0, steps) else (False,)):
                        key = cohort + ('_deranged' if deranged else '_correct')
                        geometry = coords[np.arange(len(coords))[:, None], order] if deranged else coords
                        pred = np.concatenate([np.asarray(predict_both(params, wave[i:i+B], geometry[i:i+B]))
                                               for i in range(0, len(wave), B)])
                        measurements[key] = _gate3d_azimuth_metrics(pred, te[4], az_g)
                        if k == steps:
                            final_arrays[key] = pred
                return measurements

            record = dict(config=armd, batch=B, C=C, backend=jax.default_backend(), jax=jax.__version__,
                          device=str(jax.devices()[0]), geometry_seed=571, source_seed=1000+int(armd.get('seed', 0)),
                          eval_geometry_seed=17, eval_random_seed=999, derangement_seed=5,
                          circle_radius_m=0.045, model=R.SMALL, adamw=R.CFG['adamw'], complete=False)

        rng = np.random.default_rng(1000 + int(armd.get('seed', 0)))
        matched = continuous or armd.get('geom') == 'rotated_circle'
        geometry_rng = np.random.default_rng(571) if matched else None
        hist, losses, t0 = [], [], time.time()
        for k in range(steps + 1):
            if k % 1000 == 0 or k == steps:
                h = continuous_eval(params, k) if continuous else heldout(params)
                if bank is not None:                      # also report on the K training geometries (fresh snippets)
                    spk, dk, mk, lk, azk = scene(np.random.default_rng(7), 256, pool[600:900], bank,
                                                 np.random.default_rng(17) if matched else None)
                    wk = render(jnp.asarray(spk), jnp.asarray(dk))
                    prk = np.asarray(predict(params, wk, jnp.asarray(mk)))
                    ek = np.abs((az_g[prk] - azk + 180) % 360 - 180)
                    h['train_geometries_acc10'] = float(100 * np.mean(ek <= 10))
                row = dict(step=k, **h, train_loss=float(np.mean(losses)) if losses else None, seconds=round(time.time() - t0, 1))
                if k == steps and not continuous:
                    row['permuted_coordinates'] = heldout(params, permute=True)
                hist.append(row)
                if continuous:
                    R.write_json(dest / 'result.json', dict(record, history=hist))
                losses = []
                print(armd['name'], k, json.dumps(row), flush=True)
            if k == steps:
                break
            training_bank = bank
            if armd.get('curriculum') and k < steps // 2:
                training_bank = bank[:1]
            spc, dist, mpe, lab, _ = scene(rng, B, pool[:600], training_bank, geometry_rng, continuous)
            params, st, loss = step(params, st, jnp.asarray(spc), jnp.asarray(dist), jnp.asarray(mpe), jnp.asarray(lab))
            losses.append(float(loss))
        if continuous:
            ckpt = dest / 'final-params.npz'
            R.tree_save(ckpt, params)
            parameter_digest = R.params_digest(params)
            if R.params_digest(R.tree_load(ckpt, params)) != parameter_digest:
                raise RuntimeError('Final diagnostic checkpoint reload differs')
            with R.atomic_output(dest / 'predictions.npz', 'wb') as fp:
                np.savez(fp, **final_arrays)
            record.update(complete=True, checkpoint=ckpt.name, params_digest=parameter_digest,
                          checkpoint_sha256=tb.sha256(ckpt), step=steps, history=hist, kst=R.now_kst())
            R.write_json(dest / 'result.json', record)
            continue
        runs[armd['name']] = dict(config=armd, history=hist)
        save(oname, out)
    R.MIC_LAYOUT = 'repeat'


if __name__ == '__main__':
    {'gate1': cmd_gate1, 'gate2': cmd_gate2, 'gate3': cmd_gate3, 'gate3b': cmd_gate3b, 'gate3c': cmd_gate3c, 'gate3d': cmd_gate3d, 'gate4': cmd_gate4}[sys.argv[1]]()
