"""Frozen PhaseCoder geometry interventions. Run with .artifacts/env/phasecoder/bin/python -IB."""
import hashlib
from importlib.metadata import version
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

# Set affinity before loading any numerical runtime. Helper threads inherit the mask.
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', JAX_ENABLE_COMPILATION_CACHE='false',
                  XLA_FLAGS='--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1',
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
sys.dont_write_bytecode = True

import numpy as np
from scipy.special import rel_entr, softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'recipes'))
import phasecoder_1p5m_retrain_20261202 as recipe

TRACK = recipe.tb
SMALL = recipe.TRAIN / 'params-s2-004433.npz'
SMALL_SHA = 'ae4375aeabf93788b6d8f9bd6a3530f30927c92307e57b8455f70c62fe52ecf7'
SMALL_PARAMS = '4bac4c7eaa6a9a8cebb2e9f50cf93296d424d34b54a0e0e7146526641bbaa3db'
RELEASE_STATE = '43c5b6ac598b91d5809ccc6fd8b7d48a73d0a9a8ff79dda358797c53d102ffd3'
AZ, EL, DIST = recipe.grids()
GRIDS = dict(az=AZ, el=EL, dist=DIST)
SR, FRAME, SEED = 16000, 4000, 613825
# Active right-handed rotation of row vectors by +90 degrees around z.
R90 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
MODELS = ('released_6M', 'actual_v1_1p5M')


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def wrap(deg):
    return (deg + 180) % 360 - 180


def snippets():
    # Reuse the four hash-pinned active test-clean utterances from the earlier synthetic audit.
    path = TRACK.ART / 'outputs/phasecoder-validity-20261130/scenes/scenes.json'
    assert TRACK.sha256(path) == 'e35aa00388de4103a617b2c5215b15aeb0eed201e4f7f8d087a367c50ef17e2b'
    rows = json.loads(path.read_text())['utterances']
    assert len(rows) == 4
    signals = []
    for row in rows:
        file = TRACK.ART / row['file']
        assert TRACK.sha256(file) == row['sha256']
        pcm = subprocess.check_output(['ffmpeg', '-nostdin', '-v', 'error', '-cpucount', '1', '-threads', '1',
                                       '-i', str(file), '-f', 's16le', '-acodec', 'pcm_s16le', '-threads', '1', '-'])
        dry = np.frombuffer(pcm, '<i2').astype(np.float64) / 32768
        assert len(dry) == row['samples']
        signals.append(dry)
    return signals, rows


def render(dry, start, src, mics):
    # Spherical free field. Context on both sides keeps the measured frame away from FFT boundaries.
    pad = 2048
    signal = dry[start-pad:start+FRAME+pad]
    assert len(signal) == FRAME + 2*pad
    d = np.linalg.norm(src - mics, axis=1)
    freq = np.fft.rfftfreq(len(signal), 1/SR)
    transfer = np.exp((-2j*np.pi/343) * freq[:, None] * d) / (4*np.pi*d)
    return np.fft.irfft(np.fft.rfft(signal)[:, None] * transfer, n=len(signal), axis=0)[pad:pad+FRAME]


def make_set():
    rng = np.random.default_rng(SEED)
    dry, files = snippets()
    arrays = rng.normal(size=(4, 4, 3))
    arrays /= np.linalg.norm(arrays, axis=2, keepdims=True)
    arrays *= rng.uniform(size=(4, 4, 1))**(1/3) * np.linspace(.045, .085, 4)[:, None, None]
    arrays -= arrays.mean(axis=1, keepdims=True)
    derangements = [p for p in itertools.permutations(range(4)) if all(i != j for i, j in enumerate(p))]
    scenes, waves, turned = [], [], []
    max_rotation_diff = 0.
    for a, mics in enumerate(arrays):
        for k in range(37):  # 36 active, one digital silence per array
            active = k < 36
            az = -177. + 10*k if active else 0.
            u = (k+a) % 4
            el = [-11.25, 0., 11.25, 0.][(k+3*a) % 4]
            dist = [1., 1.5, 2., 2.5][(k//4+a) % 4]
            start = files[u]['window_starts'][(k//4+a) % 2]
            az_rad, el_rad = np.deg2rad([az, el])
            src = dist*np.array([np.cos(el_rad)*np.cos(az_rad), np.cos(el_rad)*np.sin(az_rad), np.sin(el_rad)])
            perm = derangements[rng.integers(len(derangements))]
            if active:
                w = render(dry[u], start, src, mics)
                rotated = render(dry[u], start, src @ R90, mics @ R90)
                max_rotation_diff = max(max_rotation_diff, float(np.max(np.abs(w-rotated))))
                # Same gain in all paired worlds, set measured original array RMS to -26 dBFS.
                gain = 10**(-26/20) / np.sqrt(np.mean(w*w))
                wt = render(dry[u], start, src, mics @ R90) * gain
                w *= gain
            else:
                w = wt = np.zeros((FRAME, 4))
            waves.append(w.astype(np.float32))
            turned.append(wt.astype(np.float32))
            scenes.append(dict(array=a, az=az, el=el, dist=dist, active=active,
                               utterance=u if active else None, start=start if active else None, permutation=perm))
    assert max_rotation_diff < 1e-12
    waves, turned = np.stack(waves), np.stack(turned)
    assert max(np.max(abs(waves)), np.max(abs(turned))) < 1
    return arrays, scenes, waves, turned, dict(seed=SEED, utterances=files, arrays_m=arrays.tolist(),
                                               simultaneous_rotation_max_abs_wave_diff=max_rotation_diff)


def arms(arrays, scenes, w, turned):
    ids = np.array([s['array'] for s in scenes])
    pos = arrays[ids]
    p = np.array([s['permutation'] for s in scenes])
    shuffled = np.take_along_axis(pos, p[:, :, None], axis=1)
    relabeled = np.take_along_axis(w, p[:, None, :], axis=2)
    undo = p.argsort(axis=1)
    assert np.array_equal(np.take_along_axis(relabeled, undo[:, None, :], axis=2), w)
    assert np.array_equal(np.take_along_axis(shuffled, undo[:, :, None], axis=1), pos)
    # Name, audio, supplied geometry (None = all-zero embedding), reference azimuth offset.
    yield 'correct', w, pos, 0
    yield 'positions_cycle', w, pos[:, [1, 2, 3, 0]], 0
    yield 'positions_reverse', w, pos[:, ::-1], 0
    yield 'positions_random', w, shuffled, 0
    yield 'joint_relabel', relabeled, shuffled, 0
    yield 'scene_rotation', w, pos @ R90, 90
    yield 'wrong_rotation', w, pos @ R90, 0
    yield 'exchange', w, arrays[ids ^ 1], 0  # paired donors at the same bearing, different array shapes
    yield 'zero_geometry', w, None, 0
    # Extra physical pair: turn just the array, render its new delays, keep the world target fixed.
    yield 'array_turn_correct', turned, pos @ R90, 0
    yield 'array_turn_stale_positions', turned, pos, 0


def load_models():
    from flax import nnx
    import jax
    ck, config, _, _ = recipe.import_official()
    hp = config.HParams()
    model = ck.load_model(TRACK.CKPT, hp)
    digest6 = TRACK.state_fingerprint(model)[1]
    assert digest6 == RELEASE_STATE
    def count(m):
        return sum(np.size(x) for x in jax.tree_util.tree_leaves(nnx.split(m, nnx.Param, ...)[1]))
    assert count(model) == 6138437
    yield MODELS[0], model, hp, dict(params=count(model), state_sha256=digest6,
                                     path=str(TRACK.CKPT.relative_to(TRACK.ART)))
    assert TRACK.sha256(SMALL) == SMALL_SHA
    model, hp, digest1 = recipe.load_trained_model(SMALL)
    assert digest1 == SMALL_PARAMS and count(model) == 1533253
    yield MODELS[1], model, hp, dict(params=count(model), params_sha256=digest1, file_sha256=SMALL_SHA,
                                     path=str(SMALL.relative_to(TRACK.ART)), data_step=103433)


def infer(model, hp, wave, mpe):
    import jax.numpy as jnp
    ck, _, _, utils = recipe.import_official()
    batches = []
    for i in range(0, len(wave), 4):
        f = utils.get_mag_phase_features(jnp.asarray(wave[i:i+4]), hparams=hp)
        az, dist, el, emb = ck.eval_step(model, f, mpe[i:i+4])
        logits = (model.dense_azimuth(emb), model.dense_elevation(emb), model.dense_dist(emb))
        batches.append(tuple(np.asarray(x) for x in (az, el, dist, emb, *logits)))
    keys = ('az', 'el', 'dist', 'embedding', 'az_logits', 'el_logits', 'dist_logits')
    result = dict(zip(keys, map(np.concatenate, zip(*batches))))
    for head, grid in GRIDS.items():
        post = result[head]
        assert post.shape == (len(wave), len(grid)+1) and np.all(post >= 0)
        np.testing.assert_allclose(post.sum(1), 1., rtol=1e-5)
        np.testing.assert_allclose(softmax(result[head+'_logits'], axis=1), post, atol=1e-5)
    assert np.isfinite(result['embedding']).all()
    return result


def embedding_comparison(ref, new):
    ref, new = ref.astype(float), new.astype(float)
    l2 = np.linalg.norm(new-ref, axis=1)
    norm = np.linalg.norm(ref, axis=1)
    denominator = norm*np.linalg.norm(new, axis=1)
    assert np.all(denominator > 0)
    return dict(embedding_l2=l2, embedding_relative_l2=l2/norm,
                embedding_cosine=np.clip((new*ref).sum(1)/denominator, -1, 1))


def collect():
    import jax
    assert [d.platform for d in jax.devices()] == ['cpu']
    arrays, scenes, w, wt, design = make_set()
    _, _, pm, _ = recipe.import_official()
    data = {key: np.array([s[key] for s in scenes]) for key in ('active', 'array', 'az', 'el', 'dist', 'permutation')}
    for field in ('utterance', 'start'):
        data[field] = np.array([s[field] if s['active'] else -1 for s in scenes])
    inputs = list(arms(arrays, scenes, w, wt))
    design['inputs'] = {}
    for name, wave, pos, shift in inputs:
        design['inputs'][name] = dict(wave_sha256=digest(wave), positions_sha256=digest(pos) if pos is not None else None,
                                      target_shift_deg=shift)
    meta = dict(cpu_affinity=sorted(os.sched_getaffinity(0)), backend=jax.default_backend(),
                versions={p: version(p) for p in ('jax', 'jaxlib', 'flax', 'numpy', 'scipy')},
                release_commit=TRACK.COMMIT, source_sha256={p.name: TRACK.sha256(p) for p in
                    sorted((TRACK.PRISTINE/'phasecoder_jax').glob('*.py'))}, design=design, models={})
    for label, model, hp, identity in load_models():
        meta['models'][label] = identity
        for name, wave, pos, _ in inputs:
            prefix = f'{label}__{name}__'
            # The two readings of +90 degrees have literally the same input and predictions.
            if name == 'wrong_rotation':
                continue
            if pos is None:
                mpe = np.zeros((len(wave), 4, 256), dtype=np.float32)
            else:
                mpe = np.stack([pm.arbitrary_mic_geometry_embeddings(x) for x in pos]).astype(np.float32)
            assert np.isfinite(mpe).all()
            result = infer(model, hp, wave, mpe)
            if name == 'correct':
                baseline = result
            for head in GRIDS:
                data[prefix+head] = result[head]
                delta = result[head+'_logits'].astype(float) - baseline[head+'_logits']
                data[prefix+head+'_logit_abs_mean'] = np.abs(delta).mean(1)
                data[prefix+head+'_logit_abs_max'] = np.abs(delta).max(1)
                data[prefix+head+'_logit_l2'] = np.linalg.norm(delta, axis=1)
                data[prefix+head+'_centered_logit_l2'] = np.linalg.norm(delta-delta.mean(1, keepdims=True), axis=1)
            for key, values in embedding_comparison(baseline['embedding'], result['embedding']).items():
                data[prefix+key] = values
            print(label, name, flush=True)
    return meta, data


def mean(x):
    return float(np.mean(x)) if len(x) else None


def pct(mask):
    return None if not len(mask) else float(100*np.mean(mask))


def tv(p, q):
    return np.abs(p-q).sum(1)/2


def kl(p, q):
    return rel_entr(p, np.maximum(q, 1e-300)).sum(1)


def js(p, q):
    mix = (p+q)/2
    return (kl(p, mix)+kl(q, mix))/2


def folded(p, shift):
    # Merge the two equivalent endpoint bins before rolling by the signed expected rotation.
    d = p[:, :36].copy()
    d[:, 0] += p[:, 36]
    return np.column_stack((np.roll(d, shift//10, axis=1), p[:, -1]))


def head_metrics(post, ref, head, truth, active):
    grid = GRIDS[head]
    emitted = post.argmax(1) != len(grid)
    detected = active & emitted
    idx = post[:, :-1].argmax(1)
    residual = grid[idx] - truth
    err = np.abs(wrap(residual) if head == 'az' else residual)
    target = np.abs(grid[None] - truth[:, None]).argmin(1)
    target[~active] = len(grid)
    ce = -np.log(np.maximum(post[np.arange(len(post)), target], 1e-300))
    p, q = ref[active], post[active]
    ranking = np.sort(q, axis=1)
    hist = np.bincount(idx[active], minlength=len(grid))
    stats = dict(n_active=int(active.sum()), n_emitted_active=int(detected.sum()), n_silent=int((~active).sum()),
                 n_silent_abstentions=int((~active & ~emitted).sum()), recall_pct=pct(emitted[active]),
                 precision_pct=pct(active[emitted]), silence_specificity_pct=pct(~emitted[~active]),
                 mean_p_no_source_active=mean(q[:, -1]), mean_p_no_source_silent=mean(post[~active, -1]),
                 forced_mae=mean(err[active]), conditional_mae=mean(err[detected]),
                 cross_entropy_all=mean(ce), cross_entropy_active=mean(ce[active]), exact_class_active_pct=pct(q.argmax(1)==target[active]),
                 mean_true_class_p_active=mean(q[np.arange(len(q)), target[active]]),
                 confidence_active=mean(ranking[:, -1]), top2_margin_active=mean(ranking[:, -1]-ranking[:, -2]),
                 entropy_active_nats=mean(-np.sum(q*np.log(np.maximum(q, 1e-300)), axis=1)),
                 forced_class_hist_active=hist.tolist(), forced_classes=int((hist>0).sum()), modal_share_pct=float(100*max(hist)/hist.sum()),
                 paired_active=dict(top1_changed_pct=pct(p.argmax(1)!=q.argmax(1)),
                                    forced_changed_pct=pct(p[:, :-1].argmax(1)!=idx[active]),
                                    mean_TV=mean(tv(p,q)), mean_KL_ref_to_arm_nats=mean(kl(p,q)),
                                    mean_JS_nats=mean(js(p,q)), max_abs_p=float(np.abs(p-q).max())))
    if head == 'az':
        pairs = stats['paired_active']
        ref_dir = p[:, :-1] / p[:, :-1].sum(1, keepdims=True)
        arm_dir = q[:, :-1] / q[:, :-1].sum(1, keepdims=True)
        pairs.update(direction_only_mean_TV=mean(tv(ref_dir, arm_dir)),
                     direction_only_mean_JS_nats=mean(js(ref_dir, arm_dir)),
                     emits_gained=int(sum((p.argmax(1)==37) & (q.argmax(1)!=37))),
                     emits_lost=int(sum((p.argmax(1)!=37) & (q.argmax(1)==37))))
        stats.update(forced_acc10_pct=pct(err[active]<=10), conditional_acc10_pct=pct(err[detected]<=10),
                     all_active_acc10_pct=pct((emitted & (err<=10))[active]),
                     all_active_acc30_pct=pct((emitted & (err<=30))[active]))
    return stats


def paired_az(p, q, truth, shift):
    base = AZ[p[:, :-1].argmax(1)]
    pred = AZ[q[:, :-1].argmax(1)]
    both = (p.argmax(1) != 37) & (q.argmax(1) != 37)
    movement = wrap(pred-base)
    residual = np.abs(wrap(movement-shift))
    base_error = np.abs(wrap(base-truth))
    arm_error = np.abs(wrap(pred-truth-shift))
    bp, bq = folded(p, shift), folded(q, 0)
    correct_ref = (base_error <= 10) & (p.argmax(1)!=37)
    correct_arm = (arm_error <= 10) & (q.argmax(1)!=37)
    return dict(n=len(p), common_emits=int(sum(both)), forced_mean_abs_movement_deg=mean(np.abs(movement)),
                forced_median_abs_movement_deg=float(np.median(np.abs(movement))), forced_exact_shift_pct=pct(residual==0),
                forced_expected_shift_mae_deg=mean(residual), forced_within10_expected_shift_pct=pct(residual<=10),
                emitted_expected_shift_mae_deg=mean(residual[both]), emitted_within10_expected_shift_pct=pct(residual[both]<=10),
                aligned_mean_TV=mean(tv(bp,bq)), aligned_mean_JS_nats=mean(js(bp,bq)),
                forced_mae_delta_deg=mean(arm_error-base_error),
                all_active_hits_gained=int(sum(~correct_ref & correct_arm)), all_active_hits_lost=int(sum(correct_ref & ~correct_arm)))


def score(meta, data):
    from phasecoder_validity_20261130 import frame_metrics
    out = {}
    active = data['active']
    for label in MODELS:
        rows = out[label] = {}
        for name, variant in meta['design']['inputs'].items():
            ref = f'{label}__correct__'
            stored = 'scene_rotation' if name == 'wrong_rotation' else name
            prefix = f'{label}__{stored}__'
            shift = variant['target_shift_deg']
            row = rows[name] = {}
            for head in GRIDS:
                truth = data[head]
                if head == 'az':
                    truth = wrap(truth+shift)
                row[head] = head_metrics(data[prefix+head].astype(float), data[ref+head].astype(float), head, truth, active)
                pairs = row[head]['paired_active']
                for k in ('logit_abs_mean', 'logit_l2', 'centered_logit_l2'):
                    pairs['mean_'+k] = mean(data[prefix+head+'_'+k][active])
                pairs['max_abs_logit_delta'] = float(data[prefix+head+'_logit_abs_max'][active].max())
            row['weighted_cross_entropy_all'] = sum(row[h]['cross_entropy_all']*w for h,w in zip(GRIDS, recipe.LOSS_W))
            row['paired_azimuth_active'] = paired_az(data[ref+'az'][active].astype(float), data[prefix+'az'][active].astype(float),
                                                     data['az'][active], shift)
            row['embedding_active'] = {k: mean(data[prefix+'embedding_'+k][active]) for k in ('cosine', 'l2', 'relative_l2')}
            az = data[prefix+'az']
            close = np.abs(wrap(AZ[az[:, :-1].argmax(1)]-data['az']-shift)) <= 10
            hits = close & (az.argmax(1) != 37)
            row['all_active_acc10_pct_by_array'] = [pct(hits[active & (data['array']==a)]) for a in range(4)]
            previous = frame_metrics(az, wrap(data['az']+shift)[:, None], active[:, None], ~active)
            np.testing.assert_allclose(
                [row['az'][k] for k in ('conditional_mae', 'conditional_acc10_pct', 'all_active_acc10_pct',
                                        'forced_mae', 'forced_acc10_pct', 'recall_pct', 'silence_specificity_pct')],
                [previous['conditional_MAE_deg'], previous['conditional_Acc10_percent'], previous['overall_Acc10_percent'],
                 previous['diagnostic_37way_argmax']['MAE_deg'], previous['diagnostic_37way_argmax']['Acc10_percent'],
                 previous['detection_recall_percent'], previous['no_source_rate_nonspeech_percent']], atol=1e-10, rtol=0)
    return out


def main():
    archive = HERE/'predictions.npz'
    receipt = HERE/'inputs.json'
    if sys.argv[1:] == ['--rescore']:
        meta = json.loads(receipt.read_text())
        assert TRACK.sha256(archive) == meta['predictions_sha256']
        with np.load(archive, allow_pickle=False) as file:
            scores = score(meta, file)
        assert scores == json.loads((HERE/'metrics.json').read_text())
        print('Reproduced every saved metric from the paired predictions.')
        return
    if sys.argv[1:]:
        raise SystemExit('Usage: run.py [--rescore]')
    meta, data = collect()
    scores = score(meta, data)
    np.savez_compressed(archive, **data)
    meta['predictions_sha256'] = TRACK.sha256(archive)
    for path, obj in ((receipt, meta), (HERE/'metrics.json', scores)):
        path.write_text(json.dumps(obj, indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
