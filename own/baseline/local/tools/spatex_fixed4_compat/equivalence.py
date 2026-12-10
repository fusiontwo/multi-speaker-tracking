"""Numerical equivalence of the block-checkpointing overlay against the unpatched official model.

Same initial weights (seed 230), same real training items (epoch 0, items 0..B-1 of the official Dataset, cropped to
--samples so that the unpatched model fits), same RNG seed before every forward (dropout active, train mode).
Runs: official #1, official #2 (run-to-run floor), overlay. Compares loss, output and every parameter gradient.
--precision fp32 (no autocast; note the official Attention casts q/k/v to fp16 by itself) or amp (autocast fp16,
the training setting).
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlay  # noqa: E402

sys.path.insert(0, overlay.OFFICIAL_ROOT)
import torch  # noqa: E402

EXP = '/home/yereum/speech-official-XyMSS1/outputs/spatex-fixed4-retrain-20261202/exp/config.json'


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--precision', choices=['fp32', 'amp'], default='fp32')
    ap.add_argument('--micro_batch', type=int, default=1)
    ap.add_argument('--samples', type=int, default=4000)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--fraction', type=float, default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from src.helpers import utils
    from src.training import network_DeFTAN2 as nd
    from src.training import network_TACDeFTAN2 as net
    from src.training.dataset import (LibriSpeechTSEDataset as Dataset, array_agnostic_collate_fn,
                                      unpack_batch, model_auxiliary_kwargs)
    files = {f: sha(os.path.join(overlay.OFFICIAL_ROOT, 'src/training', f))
             for f in ['network_DeFTAN2.py', 'network_TACDeFTAN2.py', 'train.py', 'dataset.py']}
    dev = torch.device(a.device)
    if a.fraction and dev.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(a.fraction, 0)
    p = utils.Params(EXP)
    d = dict(p.train_data)
    d['random_seed'] = 230
    ds = Dataset(**d)
    ds.set_epoch(0)
    batch = array_agnostic_collate_fn([ds[i] for i in range(a.micro_batch)])
    mixed, gt, enrollment, azim_vec, mic_mask, mic_xyz, metadata = unpack_batch(batch, dev)
    aux = model_auxiliary_kwargs(batch, dev)
    mixed = mixed[..., :a.samples].contiguous()
    gt = gt[..., :a.samples].contiguous()
    torch.manual_seed(230)
    model = net.Net(**p.model_params).to(dev)
    model.train()
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def run():
        model.load_state_dict(init_state)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(1234)
        if dev.type == 'cuda':
            torch.cuda.manual_seed_all(1234)
            torch.cuda.reset_peak_memory_stats()
        with torch.autocast(dev.type, dtype=torch.float16, enabled=(a.precision == 'amp')):
            out, loss = model(mixed, gt, enrollment, azim_vec, mic_mask=mic_mask, mic_xyz=mic_xyz, **aux)
        loss = loss.mean()
        loss.backward()
        grads = {n: q.grad.detach().float().clone() for n, q in model.named_parameters() if q.grad is not None}
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == 'cuda' else None
        return float(loss.detach()), out.detach().float().clone(), grads, peak

    assert getattr(nd.DeFTANblock.forward_multichannel, '__wrapped__', None) is None
    l1, o1, g1, m1 = run()
    l2, o2, g2, m2 = run()
    overlay.apply_block_checkpointing()
    assert getattr(nd.DeFTANblock.forward_multichannel, '__wrapped__', None) is not None
    l3, o3, g3, m3 = run()
    overlay.remove_block_checkpointing()

    def cmp(ga, gb):
        worst_rel = 0.0
        worst_abs = 0.0
        n_exact = 0
        tot_sq = 0.0
        tot_ref = 0.0
        for n in ga:
            diff = (ga[n] - gb[n])
            worst_abs = max(worst_abs, float(diff.abs().max()))
            nr = float(ga[n].norm())
            rel = float(diff.norm()) / nr if nr > 0 else float(diff.norm())
            worst_rel = max(worst_rel, rel)
            n_exact += int(torch.equal(ga[n], gb[n]))
            tot_sq += float(diff.norm()) ** 2
            tot_ref += nr ** 2
        return {'n_params_tensors': len(ga), 'n_bitwise_equal': n_exact, 'max_abs_diff': worst_abs,
                'max_per_tensor_rel_l2': worst_rel, 'global_rel_l2': (tot_sq ** 0.5) / (tot_ref ** 0.5)}

    res = {
        'precision': a.precision, 'device': str(dev), 'micro_batch': a.micro_batch, 'samples': a.samples,
        'torch': torch.__version__, 'official_files_sha256': files,
        'loss': {'official_1': l1, 'official_2': l2, 'overlay': l3,
                 'abs_overlay_minus_official_1': abs(l3 - l1), 'abs_official_2_minus_1': abs(l2 - l1)},
        'output_max_abs': {'overlay_vs_official_1': float((o3 - o1).abs().max()),
                           'official_2_vs_1': float((o2 - o1).abs().max()),
                           'overlay_bitwise_equal_official_1': bool(torch.equal(o3, o1))},
        'grads': {'overlay_vs_official_1': cmp(g1, g3), 'official_2_vs_1': cmp(g1, g2)},
        'peak_allocated_MiB': {'official_1': m1, 'official_2': m2, 'overlay': m3},
        'files_unchanged_after': all(sha(os.path.join(overlay.OFFICIAL_ROOT, 'src/training', f)) == h
                                     for f, h in files.items()),
    }
    with open(a.out, 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({'loss': res['loss'], 'output': res['output_max_abs'],
                      'grads_overlay': res['grads']['overlay_vs_official_1'],
                      'grads_floor': res['grads']['official_2_vs_1'], 'peak': res['peak_allocated_MiB']}, indent=1))


if __name__ == '__main__':
    main()
