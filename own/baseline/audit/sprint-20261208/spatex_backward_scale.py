"""Measure the fixed-four waveform gradient when averaging before or after backward on the same input."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

# The CPU control uses the same bounded oneDNN cache as the earlier full-waveform runs.
if sys.argv[1:] == ['cpu']:
    for name in ('ONEDNN_PRIMITIVE_CACHE_CAPACITY', 'DNNL_PRIMITIVE_CACHE_CAPACITY'):
        os.environ.setdefault(name, '1')

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spatex_rank_continuation import SOURCE, TREE, dataset as ds, f, s, InterleavedRanks


def cpu_saved_tensors(directory):
    """Spill large saved activations, preserving their original dtype, shape and strides."""
    def pack(tensor):
        size = tensor.untyped_storage().nbytes()
        if size < 8 * 2**20 or tensor.device.type != 'cpu':
            return tensor.detach()
        if shutil.disk_usage(directory).free - size < 44_000_000_000:
            return tensor.detach()
        stream = tempfile.TemporaryFile(dir=directory)
        torch.save(tensor.detach(), stream)
        stream.flush()
        os.fdatasync(stream.fileno())
        os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        return stream

    def unpack(value):
        if isinstance(value, torch.Tensor):
            return value
        value.seek(0)
        return torch.load(value, weights_only=True, map_location='cpu')

    return torch.autograd.graph.saved_tensors_hooks(pack,unpack)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device', choices=('cpu','cuda'))
    args = parser.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for rel,digest in SOURCE['source_after'].items():
        assert s.sha(TREE/rel) == digest
    assert Path(ds.__file__).resolve().is_relative_to(TREE.resolve())
    cfg = s.read(s.CFG)
    if dev.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.711)
    weights = s.read(HERE.parent/'completion-20261203/resources/training-costs.json')['fixed4']['epochs'][1]['checkpoint']
    saved = s.get_pt(Path(weights['path']), weights['sha256'])
    scale = float(saved['scaler_state_dict']['scale']) if dev.type == 'cuda' else 1.
    train = ds.LibriSpeechTSEDataset(**cfg['train_data'], random_seed=cfg['random_seed'])
    epoch = 2
    train.set_epoch(epoch)
    sampler = InterleavedRanks(train,8,cfg['random_seed'])
    sampler.set_epoch(epoch)
    scene = next(iter(sampler))
    item = ds.array_agnostic_collate_fn([train[scene]])
    inputs = ds.unpack_batch(item,dev)
    mix,target,en,az,mask,xyz,_ = inputs
    seed = f.train._epoch_seed(cfg['random_seed'],epoch)
    f.overlay.apply_block_checkpointing()
    net = f.net.Net(**cfg['model_params']).to(dev).train()
    base = {}
    results = []
    for divisor in (1,1,8):
        net.load_state_dict(saved['model_state_dict'])
        net.zero_grad(set_to_none=True)
        f.train.set_random_seed(seed,dev.type=='cuda',rank=0,deterministic=cfg['deterministic'])
        cache = cpu_saved_tensors(HERE.parents[1]/'.artifacts/staging') if dev.type=='cpu' else nullcontext()
        with cache, torch.autocast(dev.type,dtype=torch.float16,enabled=dev.type=='cuda'):
            wave,loss=net(mix,target,en,az,mic_mask=mask,mic_xyz=xyz,**ds.model_auxiliary_kwargs(item,dev))
            loss = loss.mean()
        (scale*(loss/divisor)).backward()
        grads = {k: p.grad.detach().float().cpu().mul(divisor/scale)
                 for k,p in net.named_parameters() if p.grad is not None}
        nonfinite = [name for name, value in grads.items() if not torch.isfinite(value).all()]
        if not base:
            base = grads
        assert base.keys() == grads.keys()
        def difference(prefix):
            keys=[k for k in grads if k.startswith(prefix)]
            if not keys or any(k in nonfinite or not torch.isfinite(base[k]).all() for k in keys):
                return None
            err=sum((grads[k].double()-base[k].double()).square().sum() for k in keys)
            denom=sum(base[k].double().square().sum() for k in keys)
            return float((err/denom).sqrt()) if denom > 0 else None
        results.append(dict(loss=float(loss.detach()), waveform_sha256=hashlib.sha256(
            wave.detach().float().cpu().contiguous().numpy()).hexdigest(), loss_divisor=divisor,
            relative_gradient_l2={key or 'all':difference(key) for key in ('','encoder.','mix_blocks.','azim_embedding.')},
            nonfinite_gradients=nonfinite,gradient_tensors=len(grads)))
    assert len({v['waveform_sha256'] for v in results}) == 1
    out = dict(checkpoint=weights['sha256'],source=SOURCE['source_after'],torch=str(torch.__version__),device=dev.type,
               hardware=torch.cuda.get_device_name() if dev.type=='cuda' else 'CPU',
               amp_scale=scale,epoch=epoch,scene=scene,input_sha256=s.tensor_hash(item['mixture']),runs=results)
    s.dump(HERE/f'spatex-backward-scale-{dev.type}.json',out)
    print(json.dumps(results))


if __name__ == '__main__':
    main()
