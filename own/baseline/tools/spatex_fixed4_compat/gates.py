"""SPATEX fixed-4 training-path stage gates (no data or checkpoint written; one JSON result per run).

  --mode optstep : two full official optimizer steps (src.training.train.train_epoch_accumulated: GradScaler, unscale, clip 0.5,
                   non-finite checks, Adam 5e-4) on in-memory official training items cropped to --samples, from the same
                   initial weights / optimizer / scaler state and seed, for: unpatched official #1, unpatched official #2 (repeat
                   floor), overlay. Compares every parameter/buffer, Adam exp_avg / exp_avg_sq / step and the scaler scale.
  --mode tiny    : Gate 3. --n_scenes official training items (epoch 0, indices 0..n-1, full 2-s scenes, held in memory, with
                   the dataset's own source components) trained with the official step function (micro-batch 1, accumulation
                   --accum) for --minutes; every --eval_every passes: training loss, reference-channel SI-SNRi on the training
                   scenes, interference leakage, gradient norms (pre-clip, from clip_grad_norm_), and a target-switch test
                   (target DOA replaced by interferer 1's DOA).
Usage: cwd = official tree root; python -I -B gates.py --mode ... --device ... --out JSON
"""
import argparse
import json
import math
import os
import random
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlay  # noqa: E402

sys.path.insert(0, overlay.OFFICIAL_ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402

CFG = '/home/yereum/speech-official-XyMSS1/outputs/spatex-fixed4-retrain-20261202/run/config.json'


def si_snr(y, t):
    a = np.dot(y, t) / np.dot(t, t)
    return 10 * np.log10(np.sum((a * t) ** 2) / np.sum((a * t - y) ** 2))


def build(device, return_components=False):
    from src.helpers import utils
    from src.training import network_TACDeFTAN2 as net
    from src.training.dataset import LibriSpeechTSEDataset as Dataset
    p = utils.Params(CFG)
    d = dict(p.train_data)
    d['random_seed'] = 230
    if return_components:
        d['return_source_components'] = True
    ds = Dataset(**d)
    ds.set_epoch(0)
    torch.manual_seed(230)
    model = net.Net(**p.model_params).to(device)
    return p, ds, model, net


def collate(items):
    from src.training.dataset import array_agnostic_collate_fn
    clean = [{k: v for k, v in it.items() if k not in ('source_components', 'source_directions')} for it in items]
    return array_agnostic_collate_fn(clean)


def make_optim_scaler(p, model, net, device):
    from torch.cuda.amp import GradScaler
    opt = net.optimizer(model, **p.optim)
    scaler = GradScaler(init_scale=p.amp_init_scale, growth_factor=p.amp_growth_factor,
                        backoff_factor=p.amp_backoff_factor, growth_interval=p.amp_growth_interval,
                        enabled=(device.type == 'cuda' and p.use_amp))
    return opt, scaler


def official_steps(model, opt, scaler, batches, device, p, accum):
    from src.training import train as T
    return T.train_epoch_accumulated(model, device, opt, batches, None, None, epoch=0, scaler=scaler,
                                     grad_clip_norm=p.grad_clip_norm, use_amp=p.use_amp, amp_dtype=torch.float16,
                                     fail_on_nonfinite=p.fail_on_nonfinite, skip_nonfinite_gradients=p.skip_nonfinite_gradients,
                                     max_nonfinite_gradient_skips_per_epoch=p.max_nonfinite_gradient_skips_per_epoch,
                                     accumulation_steps=accum)


def mode_optstep(a, device):
    p, ds, model, net = build(device)
    items = [ds[i] for i in range(a.opt_steps * a.accum)]
    batches = []
    for it in items:
        b = collate([it])
        b['mixture'] = b['mixture'][..., :a.samples].contiguous()
        b['target'] = b['target'][..., :a.samples].contiguous()
        batches.append(b)
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def run():
        model.load_state_dict(init)
        opt, scaler = make_optim_scaler(p, model, net, device)
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(1234)
            torch.cuda.reset_peak_memory_stats()
        res = official_steps(model, opt, scaler, batches, device, p, a.accum)
        st = {k: v.detach().clone() for k, v in model.state_dict().items()}
        osd = opt.state_dict()
        ostate = {}
        for pid, s in osd['state'].items():
            for k, v in s.items():
                ostate['%s/%s' % (pid, k)] = v.detach().clone() if torch.is_tensor(v) else torch.tensor(float(v))
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else None
        return res['loss'], st, ostate, float(scaler.get_scale()) if scaler.is_enabled() else None, peak

    def cmp(x, y):
        n_eq = sum(int(torch.equal(x[k], y[k])) for k in x)
        mx = max(float((x[k].double() - y[k].double()).abs().max()) for k in x)
        rel = max((float((x[k].double() - y[k].double()).norm()) / max(float(x[k].double().norm()), 1e-30)) for k in x)
        return {'tensors': len(x), 'bitwise_equal': n_eq, 'max_abs_diff': mx, 'max_rel_l2': rel}

    l1, s1, o1, c1, m1 = run()
    l2, s2, o2, c2, m2 = run()
    overlay.apply_block_checkpointing()
    l3, s3, o3, c3, m3 = run()
    overlay.remove_block_checkpointing()
    moved = max(float((s1[k].double() - init[k].double()).abs().max()) for k in s1)
    return {'mode': 'optstep', 'device': str(device), 'amp': device.type == 'cuda' and p.use_amp, 'samples': a.samples,
            'accumulation': a.accum, 'optimizer_steps': a.opt_steps, 'micro_batches': len(batches),
            'train_loss': {'official_1': l1, 'official_2': l2, 'overlay': l3},
            'scaler_scale': {'official_1': c1, 'official_2': c2, 'overlay': c3},
            'params_overlay_vs_official_1': cmp(s1, s3), 'params_official_2_vs_1': cmp(s1, s2),
            'adam_state_overlay_vs_official_1': cmp(o1, o3), 'adam_state_official_2_vs_1': cmp(o1, o2),
            'max_param_change_from_init': moved, 'peak_allocated_MiB': {'official_1': m1, 'official_2': m2, 'overlay': m3}}


def mode_tiny(a, device):
    overlay.apply_block_checkpointing()
    p, ds, model, net = build(device, return_components=True)
    from src.training.dataset import unpack_batch, model_auxiliary_kwargs
    items = [ds[i] for i in range(a.n_scenes)]
    opt, scaler = make_optim_scaler(p, model, net, device)
    norms = []
    orig_clip = torch.nn.utils.clip_grad_norm_

    def clip(params, max_norm, *args, **kw):
        n = orig_clip(params, max_norm, *args, **kw)
        norms.append(float(n))
        return n
    torch.nn.utils.clip_grad_norm_ = clip

    def evaluate(switch=False):
        model.eval()
        out = []
        with torch.no_grad():
            for it in items:
                b = collate([it])
                if switch:
                    az1 = it['metadata']['source_azimuths_deg'][1]
                    b['azim_vec'] = ds._get_azim_vector(az1).unsqueeze(0).float()
                mixed, gt, enr, azv, mm, xyz, md = unpack_batch(b, device)
                aux = model_auxiliary_kwargs(b, device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                    y = model(mixed, None, enr, azv, mic_mask=mm, mic_xyz=xyz, **aux)
                y0 = y[0, 0].float().cpu().numpy().astype(np.float64)
                comp = it['source_components'].numpy().astype(np.float64)  # [n_src, M, T]: target reverb, interferers
                tgt = it['target'][0].numpy().astype(np.float64)
                mix = it['mixture'][0].numpy().astype(np.float64)
                i1, i2 = comp[1, 0], comp[2, 0]
                out.append({'si_snri': si_snr(y0, tgt) - si_snr(mix, tgt), 'si_snr_target': si_snr(y0, tgt),
                            'si_snr_int1': si_snr(y0, i1), 'si_snr_int2': si_snr(y0, i2),
                            'si_snr_int_sum': si_snr(y0, i1 + i2), 'mix_si_snr_int1': si_snr(mix, i1),
                            'mix_si_snr_int_sum': si_snr(mix, i1 + i2)})
        model.train()
        keys = out[0].keys()
        return {k: float(np.mean([o[k] for o in out])) for k in keys} | {
            'frac_closer_to_int1_than_target': float(np.mean([o['si_snr_int1'] > o['si_snr_target'] for o in out]))}

    t0 = time.time()
    gen = random.Random(230)
    n = 0
    if a.state and os.path.exists(a.state):  # Gate 3 continuation (amendment 2026-12-02 20:0x): resume the saved state
        st = torch.load(a.state, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model_state_dict'])
        opt.load_state_dict(st['optim_state_dict'])
        scaler.load_state_dict(st['scaler_state_dict'])
        n = int(st['passes'])
        gen.setstate(st['shuffle_rng_state'])
    n0 = n
    curve = [{'pass': n, 'optimizer_steps': n * a.n_scenes // a.accum, 'eval': evaluate(), 'switch': evaluate(True)}]
    losses = []
    while time.time() - t0 < a.minutes * 60:
        order = list(range(a.n_scenes))
        gen.shuffle(order)
        batches = [collate([items[i]]) for i in order]
        torch.manual_seed(1000 + n)
        res = official_steps(model, opt, scaler, batches, device, p, a.accum)
        n += 1
        losses.append(res['loss'])
        if (n - n0) % a.eval_every == 0:
            curve.append({'pass': n, 'optimizer_steps': n * a.n_scenes // a.accum, 'train_loss': res['loss'],
                          'eval': evaluate(), 'switch': evaluate(True),
                          'grad_norm_recent': {'mean': float(np.mean(norms[-50:])), 'max': float(np.max(norms[-50:])),
                                               'finite': bool(np.isfinite(norms[-50:]).all()),
                                               'frac_clipped': float(np.mean(np.asarray(norms[-50:]) > p.grad_clip_norm))},
                          'scaler_scale': float(scaler.get_scale()), 'elapsed_min': (time.time() - t0) / 60})
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in curve[-1]['eval'].items()}
                             | {'pass': n, 'loss': round(res['loss'], 4), 'switch_frac': curve[-1]['switch'][
                                 'frac_closer_to_int1_than_target']}), flush=True)
    if (n - n0) % a.eval_every:
        curve.append({'pass': n, 'optimizer_steps': n * a.n_scenes // a.accum, 'train_loss': losses[-1],
                      'eval': evaluate(), 'switch': evaluate(True), 'elapsed_min': (time.time() - t0) / 60})
    torch.nn.utils.clip_grad_norm_ = orig_clip
    if a.state:
        payload = {'model_state_dict': model.state_dict(), 'optim_state_dict': opt.state_dict(),
                   'scaler_state_dict': scaler.state_dict(), 'passes': n, 'shuffle_rng_state': gen.getstate()}
        # Each pass ends at an optimizer boundary; dropout for the next pass is seeded by n.
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(a.state)), delete=False) as f:
            temp_path = f.name
            try:
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())
                os.replace(temp_path, a.state)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
    return {'mode': 'tiny', 'start_pass': n0, 'state': a.state, 'device': str(device), 'n_scenes': a.n_scenes, 'accumulation': a.accum, 'micro_batch': 1,
            'passes': n, 'optimizer_steps': n * a.n_scenes // a.accum, 'train_loss_per_pass': losses,
            'grad_norms': {'n': len(norms), 'all_finite': bool(np.isfinite(norms).all()), 'first10': norms[:10],
                           'last10': norms[-10:], 'median': float(np.median(norms)) if norms else None},
            'curve': curve, 'wall_min': (time.time() - t0) / 60,
            'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else None}


def mode_val(a, device):
    """Gate 4: continue the official run from run/1.pt (model, Adam, LR scheduler, GradScaler via utils.load_checkpoint) on fresh
    official training scenes of epoch 2 (seeded as the trainer would), micro-batch 1 x accumulation 8 (release), in chunks of
    --chunk scenes; validation SI-SNRi (official network.metrics via eval.test_epoch, AMP, eval batch 8) on the first --val_scenes
    scenes of the official validation set (seed 42) before training and after every chunk. Nothing is saved."""
    overlay.apply_block_checkpointing()
    from src.helpers import utils
    from src.training import train as T
    from src.training.eval import test_epoch
    from src.training.dataset import LibriSpeechTSEDataset as Dataset, array_agnostic_collate_fn
    p, ds, model, net = build(device)
    opt, scaler = make_optim_scaler(p, model, net, device)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, **p.lr_sched)
    ck = '/home/yereum/speech-official-XyMSS1/outputs/spatex-fixed4-retrain-20261202/run/1.pt'
    utils.load_checkpoint(ck, model, optim=opt, lr_sched=sched, scaler=scaler)
    vd = dict(p.val_data)
    vd['random_seed'] = 42
    vds = Dataset(**vd)
    vloader = torch.utils.data.DataLoader(torch.utils.data.Subset(vds, list(range(a.val_scenes))), batch_size=8,
                                          collate_fn=array_agnostic_collate_fn, num_workers=3, pin_memory=True)

    def validate():
        m = test_epoch(model, device, vloader, None, net.metrics, epoch=0, use_amp=True, amp_dtype=torch.float16)
        return {k: float(v) for k, v in m.items()}
    epoch = 2
    ds.set_epoch(epoch)
    seed = T._epoch_seed(230, epoch)
    T.set_random_seed(seed, use_cuda=device.type == 'cuda', rank=0, deterministic=False)
    gen = torch.Generator()
    gen.manual_seed(T._process_seed(seed, 0))
    perm = torch.randperm(len(ds), generator=gen).tolist()
    t0 = time.time()
    curve = [{'scenes_after_run1': 0, 'optimizer_steps_total': 750, 'val': validate(), 'elapsed_min': (time.time() - t0) / 60}]
    print(json.dumps({'scenes': 0, 'val_si_snri': curve[-1]['val']['scale_invariant_signal_noise_ratio_i']}), flush=True)
    done = 0
    for c in range(a.chunks):
        idx = perm[c * a.chunk:(c + 1) * a.chunk]
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=1, collate_fn=array_agnostic_collate_fn,
                                             num_workers=3, pin_memory=True, worker_init_fn=T.seed_data_worker)
        res = official_steps(model, opt, scaler, loader, device, p, 8)
        done += len(idx)
        curve.append({'scenes_after_run1': done, 'optimizer_steps_total': 750 + done // 8, 'train_loss': res['loss'],
                      'val': validate(), 'scaler_scale': float(scaler.get_scale()), 'elapsed_min': (time.time() - t0) / 60})
        print(json.dumps({'scenes': done, 'loss': res['loss'], 'val_si_snri': curve[-1]['val']['scale_invariant_signal_noise_ratio_i']}),
              flush=True)
    v = [x['val']['scale_invariant_signal_noise_ratio_i'] for x in curve]
    return {'mode': 'val', 'device': str(device), 'start_checkpoint': ck, 'val_scenes': a.val_scenes, 'chunk_scenes': a.chunk,
            'chunks': a.chunks, 'curve': curve, 'val_si_snri': v,
            'criterion': 'final >= +1 dB and increasing between the compared points (PROTOCOL.md 18:53 registration)',
            'gate4_pass': bool(v[-1] >= 1.0 and all(b > a_ for a_, b in zip(v, v[1:]))), 'wall_min': (time.time() - t0) / 60,
            'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else None}


def mode_switchref(a, device):
    """Diagnostic for Gate 3 (v): the same 16 training scenes and the same target-switch measurement with a given checkpoint
    (no training): the released, fully trained variable-array 85.pt (identical model_params) and/or run/1.pt."""
    from src.helpers import utils
    from src.training.dataset import unpack_batch, model_auxiliary_kwargs
    p, ds, model, net = build(device, return_components=True)
    items = [ds[i] for i in range(a.n_scenes)]
    res = {}
    for ck in a.ckpts.split(','):
        utils.load_checkpoint(ck, model)
        model.eval()
        per = {}
        for switch in (False, True):
            rows = []
            with torch.no_grad():
                for it in items:
                    b = collate([it])
                    if switch:
                        b['azim_vec'] = ds._get_azim_vector(it['metadata']['source_azimuths_deg'][1]).unsqueeze(0).float()
                    mixed, gt, enr, azv, mm, xyz, md = unpack_batch(b, device)
                    aux = model_auxiliary_kwargs(b, device)
                    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                        y = model(mixed, None, enr, azv, mic_mask=mm, mic_xyz=xyz, **aux)
                    y0 = y[0, 0].float().cpu().numpy().astype(np.float64)
                    comp = it['source_components'].numpy().astype(np.float64)
                    tgt = it['target'][0].numpy().astype(np.float64)
                    mix = it['mixture'][0].numpy().astype(np.float64)
                    rows.append({'si_snri': si_snr(y0, tgt) - si_snr(mix, tgt), 'si_snr_target': si_snr(y0, tgt),
                                 'si_snr_int1': si_snr(y0, comp[1, 0]), 'si_snr_int_sum': si_snr(y0, comp[1, 0] + comp[2, 0]),
                                 'az_target': it['metadata']['source_azimuths_deg'][0],
                                 'az_int1': it['metadata']['source_azimuths_deg'][1]})
            agg = {k: float(np.mean([r[k] for r in rows])) for k in ('si_snri', 'si_snr_target', 'si_snr_int1', 'si_snr_int_sum')}
            agg['frac_closer_to_int1_than_target'] = float(np.mean([r['si_snr_int1'] > r['si_snr_target'] for r in rows]))
            per['switch' if switch else 'normal'] = {'mean': agg, 'rows': rows}
        res[ck] = per
        print(ck, json.dumps({k: {kk: round(vv, 3) for kk, vv in v['mean'].items()} for k, v in per.items()}), flush=True)
    return {'mode': 'switchref', 'n_scenes': a.n_scenes, 'results': res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['optstep', 'tiny', 'val', 'switchref'], required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--samples', type=int, default=2000)
    ap.add_argument('--accum', type=int, default=2)
    ap.add_argument('--opt-steps', type=int, default=2)
    ap.add_argument('--n_scenes', type=int, default=16)
    ap.add_argument('--minutes', type=float, default=20)
    ap.add_argument('--eval_every', type=int, default=10)
    ap.add_argument('--fraction', type=float, default=None)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--val_scenes', type=int, default=200)
    ap.add_argument('--ckpts', default='')
    ap.add_argument('--state', default='')
    ap.add_argument('--chunk', type=int, default=600)
    ap.add_argument('--chunks', type=int, default=2)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if a.fraction and device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(a.fraction, 0)
    res = {'optstep': mode_optstep, 'tiny': mode_tiny, 'val': mode_val, 'switchref': mode_switchref}[a.mode](a, device)
    res['torch'] = torch.__version__
    res['official_tree'] = overlay.OFFICIAL_ROOT + ' @ 9d0cd2d5 (unchanged)'
    with open(a.out, 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('curve', 'train_loss_per_pass')}, indent=1)[:3000])


if __name__ == '__main__':
    main()
