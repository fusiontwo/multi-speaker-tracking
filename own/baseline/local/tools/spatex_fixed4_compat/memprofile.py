"""Exact GPU memory profile of one official SPATEX fixed-4 training micro-step (forward + backward, AMP fp16).

Usage: python -I memprofile.py --mode official|ckpt --micro_batch N --out JSON [--fraction F] [--history PICKLE]
Real batch: items 0..N-1 of the official training Dataset at epoch 0 (configs/spatex_fixed4.json as prepared in exp/).
Records memory_allocated before/after every DeFTAN block, TAC block, encoder, decoder; the peak; and on OOM the live
allocations grouped by the source line that allocated them (torch.cuda.memory._record_memory_history).
"""
import argparse
import collections
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlay  # noqa: E402

sys.path.insert(0, overlay.OFFICIAL_ROOT)
import torch  # noqa: E402

EXP = '/home/yereum/speech-official-XyMSS1/outputs/spatex-fixed4-retrain-20261202/exp/config.json'
MiB = 1024.0 ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['official', 'ckpt'], required=True)
    ap.add_argument('--micro_batch', type=int, default=1)
    ap.add_argument('--fraction', type=float, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--history', default=None)
    ap.add_argument('--eval_only', action='store_true')
    a = ap.parse_args()

    if a.mode == 'ckpt':
        overlay.apply_block_checkpointing()
    from src.helpers import utils
    from src.training import network_TACDeFTAN2 as net
    from src.training.dataset import (LibriSpeechTSEDataset as Dataset, array_agnostic_collate_fn,
                                      unpack_batch, model_auxiliary_kwargs)

    dev = torch.device('cuda:0')
    if a.fraction:
        torch.cuda.set_per_process_memory_fraction(a.fraction, 0)
    p = utils.Params(EXP)
    d = dict(p.train_data)
    d['random_seed'] = 230
    ds = Dataset(**d)
    ds.set_epoch(0)
    batch = array_agnostic_collate_fn([ds[i] for i in range(a.micro_batch)])
    torch.manual_seed(230)
    model = net.Net(**p.model_params).to(dev)
    model.train(not a.eval_only)
    n_params = sum(x.numel() for x in model.parameters())

    rec = []
    def mark(name):
        torch.cuda.synchronize()
        rec.append({'at': name, 'allocated_MiB': torch.cuda.memory_allocated() / MiB,
                    'peak_MiB': torch.cuda.max_memory_allocated() / MiB})

    def wrap_block(i, block):
        cls_fn = type(block).forward_multichannel
        def f(x, mic_mask, coattention=True):
            mark('block%d.in' % i)
            y = cls_fn(block, x, mic_mask, coattention)
            mark('block%d.out' % i)
            return y
        block.forward_multichannel = f
    for i, b in enumerate(model.mix_blocks):
        wrap_block(i, b)
    shapes = {}
    def att_hook(name):
        def h(mod, inp, out):
            shapes[name] = {'input': list(inp[0].shape), 'output': list(out.shape)}
        return h
    model.mix_blocks[0].inter_att.fn.register_forward_hook(att_hook('block0.inter_att'))
    model.mix_blocks[0].intra_att.fn.register_forward_hook(att_hook('block0.intra_att'))
    for nm in ['encoder', 'encoder_tac', 'spk_encoder', 'decoder']:
        m = getattr(model, nm, None)
        if m is not None:
            m.register_forward_pre_hook(lambda mod, inp, nm=nm: mark(nm + '.in'))
            m.register_forward_hook(lambda mod, inp, out, nm=nm: mark(nm + '.out'))
    for i, t in enumerate(getattr(model, 'block_tacs', [])):
        t.register_forward_hook(lambda mod, inp, out, i=i: mark('tac%d.out' % i))

    mixed, gt, enrollment, azim_vec, mic_mask, mic_xyz, metadata = unpack_batch(batch, dev)
    aux = model_auxiliary_kwargs(batch, dev)
    torch.cuda.reset_peak_memory_stats()
    mark('start(model+batch)')
    if a.history:
        torch.cuda.memory._record_memory_history(max_entries=200000)
    result = {'mode': a.mode, 'micro_batch': a.micro_batch, 'fraction': a.fraction, 'n_params': n_params,
              'torch': torch.__version__, 'device': torch.cuda.get_device_name(0),
              'total_MiB': torch.cuda.get_device_properties(0).total_memory / MiB}
    t0 = time.time()
    try:
        ctx = torch.no_grad() if a.eval_only else torch.enable_grad()
        with ctx, torch.autocast('cuda', dtype=torch.float16):
            if a.eval_only:
                out = model(mixed, None, enrollment, azim_vec, mic_mask=mic_mask, mic_xyz=mic_xyz, **aux)
                loss = None
            else:
                out, loss = model(mixed, gt, enrollment, azim_vec, mic_mask=mic_mask, mic_xyz=mic_xyz, **aux)
        mark('forward_end')
        if loss is not None:
            (loss.mean() * 1024.0).backward()
            mark('backward_end')
            result['loss'] = float(loss.mean())
        result['status'] = 'ok'
    except torch.OutOfMemoryError as e:
        result['status'] = 'OOM'
        result['oom_message'] = str(e).split('\n')[0][:400]
        mark('at_OOM')
        if a.history:
            snap = torch.cuda.memory._snapshot()
            torch.cuda.memory._record_memory_history(enabled=None)
            by_line = collections.Counter()
            n_by_line = collections.Counter()
            for seg in snap['segments']:
                for blk in seg['blocks']:
                    if blk['state'] != 'active_allocated':
                        continue
                    frames = blk.get('frames') or []
                    key = 'unknown'
                    for fr in frames:
                        fn = fr.get('filename', '')
                        if 'spatex/src' in fn:
                            key = '%s:%d' % (fn.split('spatex/')[-1], fr.get('line', 0))
                            break
                    by_line[key] += blk['size']
                    n_by_line[key] += 1
            result['live_at_oom_by_source_line_MiB'] = [
                {'line': k, 'MiB': round(v / MiB, 1), 'n_tensors': n_by_line[k]}
                for k, v in by_line.most_common(25)]
            with open(a.history, 'wb') as fh:
                pickle.dump({'by_line': dict(by_line)}, fh)
    result['wall_s'] = time.time() - t0
    result['peak_allocated_MiB'] = torch.cuda.max_memory_allocated() / MiB
    result['peak_reserved_MiB'] = torch.cuda.max_memory_reserved() / MiB
    result['marks'] = rec
    result['attention_shapes'] = shapes
    deltas = []
    for i in range(len(model.mix_blocks)):
        ins = [r for r in rec if r['at'] == 'block%d.in' % i]
        outs = [r for r in rec if r['at'] == 'block%d.out' % i]
        if ins and outs:
            deltas.append({'block': i, 'retained_MiB': outs[0]['allocated_MiB'] - ins[0]['allocated_MiB'],
                           'transient_peak_above_in_MiB': outs[0]['peak_MiB'] - ins[0]['allocated_MiB']})
    result['per_block'] = deltas
    with open(a.out, 'w') as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k: result[k] for k in ['mode', 'micro_batch', 'status', 'peak_allocated_MiB', 'wall_s']}))


if __name__ == '__main__':
    main()
