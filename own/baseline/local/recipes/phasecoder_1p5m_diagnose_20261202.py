"""P15 diagnosis (2026-12-02 15:0x, coordinator request): is the azimuth failure of the INDEPENDENT RETRAIN a data/label
problem or an optimisation/scale problem? Runs the RELEASED 6M checkpoint (pristine 7db2e47c, Track-B copy, unmodified
weights) on our fixed synthetic validation set (the exact set used for checkpoint selection), next to our 1.5M checkpoints.
No RSL2019 / LOCATA data is read. GPU under the S lease (XLA_PYTHON_CLIENT_MEM_FRACTION=0.16).

  python -I -B recipes/phasecoder_1p5m_diagnose_20261202.py synth      -> outputs/.../diagnose-synthetic.json
  python -I -B recipes/phasecoder_1p5m_diagnose_20261202.py trainbatch -> per-head CE of the final model on training batches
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

PAPER_APPENDIX_G = {3: (80.24, 14.6), 4: (10.27, 85.7), 5: (5.67, 93.4), 6: (4.15, 95.7), 7: (3.34, 96.8), 8: (3.03, 97.1)}


def setup():
    import jax
    assert os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION') == '0.16'
    jax.config.update('jax_compilation_cache_dir', str(R.OUT / 'jax-cache'))
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.0)
    return jax


def models():
    from flax import nnx
    checkpoint_utils, model_hparams, phasecoder_model, utils = R.import_official()
    official = checkpoint_utils.load_model(checkpoint_path=tb.CKPT, hparams=model_hparams.HParams())
    digest = tb.state_fingerprint(official)[1]
    g6, p6, r6 = nnx.split(official, nnx.Param, ...)
    out = {'6M_released_checkpoint': (model_hparams.HParams(), g6, p6, r6, utils, digest)}
    st = json.loads((R.TRAIN / 'state.json').read_text())
    hp, gd, params, rest, ut = R.build(R.SMALL)
    for name, tag in (('1p5m_final_' + st['final'], st['final']), ('1p5m_stage1_selected_' + st['stage1_selected'], st['stage1_selected']),
                      ('1p5m_step0_random_reference', 's1-000000')):
        ck = [c for c in st['checkpoints'] if c['tag'] == tag][-1]
        p = R.tree_load(R.TRAIN / ck['params'], params)
        out[name] = (hp, gd, p, rest, ut, R.params_digest(p))
    return out


def cmd_synth():
    import numpy as np
    jax = setup()
    t0 = time.time()
    ms = models()
    esc_val = R.load_esc({5})
    first = next(iter(ms.values()))
    fns0 = R.make_fns(first[1], first[3], first[0], first[4])
    val_sets, wave_sha = R.build_val(fns0, esc_val)
    st = json.loads((R.TRAIN / 'state.json').read_text())
    logged = st['segments'][-1].get('val_wave_sha256')
    res = dict(kst=R.now_kst(), val_wave_sha256=wave_sha, val_wave_sha256_logged_by_last_training_segment=logged,
               same_validation_set_as_training=(wave_sha == logged), models={},
               paper_appendix_G_6M_unseen_synthetic={str(k): dict(az_MAE=v[0], az_Acc10=v[1]) for k, v in PAPER_APPENDIX_G.items()})
    for name, (hp, gd, p, rest, ut, digest) in ms.items():
        fns = R.make_fns(gd, rest, hp, ut)
        v = R.run_val(fns, p, val_sets)
        res['models'][name] = dict(params_digest=digest, val=v)
        for var in v:
            print(name, var, 'loss %.3f azMAE %.2f Acc10 %.1f' % (v[var]['loss'], v[var]['az_mae37'], v[var]['az_acc10_37']),
                  {C: (round(r['az_mae37'], 1), round(r['az_acc10_37'], 1), round(r['el_mae'], 1), round(r['di_mae'], 2))
                   for C, r in v[var]['by_mics'].items()}, flush=True)
    mem = jax.devices()[0].memory_stats() or {}
    res['peak_gpu_bytes'] = mem.get('peak_bytes_in_use')
    res['seconds'] = round(time.time() - t0, 1)
    R.write_json(R.OUT / 'diagnose-synthetic.json', res)
    print('wrote', R.OUT / 'diagnose-synthetic.json', res['same_validation_set_as_training'])


def cmd_trainbatch():
    """Per-head cross-entropy of the final model and the 6M checkpoint on 8 training-distribution micro-batches (fresh
    rooms from the validation bank are NOT used here: the last ring shards on disk, clean Stage-1 data)."""
    import jax.numpy as jnp
    import numpy as np
    setup()
    ms = models()
    shards = sorted(R.RING.glob('shard-*.npz'))[-4:]
    win = R.Window()
    win.shards = {int(p.stem.split('-')[1]): R.load_shard(p) for p in shards}
    win.keys = sorted(win.shards)
    win.counts = [len(win.shards[k]['length']) for k in win.keys]
    pool = R.load_pool(R.train_pool_files(0, 300))
    rng = np.random.default_rng([R.SEED_TRAIN, 99])
    batches = [R.assemble(rng, int(C), 128, win, pool, None) for C in (3, 4, 5, 6, 7, 8, 4, 8)]
    out = dict(kst=R.now_kst(), shards=[p.name for p in shards], models={})
    for name, (hp, gd, p, rest, ut, digest) in ms.items():
        if 'step0' in name:
            continue
        fns = R.make_fns(gd, rest, hp, ut)
        ce = []
        for b in batches:
            w = fns['wave'](R.to_device(b))
            r = fns['eval_wave'](p, w, jnp.asarray(b['mpe']), jnp.asarray(b['lab']))
            src = b['lab'][:, 0] != R.NO_AZ
            ce.append([float(np.asarray(r[k])[src].mean()) for k in range(3)])
        ce = np.array(ce).mean(axis=0)
        out['models'][name] = dict(ce_azimuth_on_source_examples=ce[0], ce_elevation=ce[1], ce_distance=ce[2],
                                   ln36=float(np.log(36)), ln37=float(np.log(37)))
        print(name, out['models'][name], flush=True)
    R.write_json(R.OUT / 'diagnose-trainbatch.json', out)


if __name__ == '__main__':
    {'synth': cmd_synth, 'trainbatch': cmd_trainbatch}[sys.argv[1]]()
