"""Compare the single-device accumulation path with the published one-scene-per-rank activity gradient."""
import copy
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch.utils.data.distributed import DistributedSampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spatex_transfer import ds, f, s


def first_epoch_orders(size, epoch, seed):
    ranks = [DistributedSampler(range(size), num_replicas=8, rank=r, seed=seed) for r in range(8)]
    for sampler in ranks:
        sampler.set_epoch(epoch)
    order = [sid for batch in zip(*ranks, strict=True) for sid in batch]
    native_seed = f.train._process_seed(f.train._epoch_seed(seed, epoch), 0)
    g = torch.Generator().manual_seed(native_seed)
    loader = torch.utils.data.DataLoader(range(size), batch_size=1, generator=g, shuffle=True)
    local = [int(idx.item()) for idx in loader]
    return order, local


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg = s.read(s.CFG)
    train = ds.LibriSpeechTSEDataset(**cfg['train_data'], random_seed=cfg['random_seed'])
    train.set_epoch(0)
    order, local = first_epoch_orders(len(train), 0, cfg['random_seed'])
    assert len(train) == 10000 and set(order) == set(local) == set(range(len(train)))
    weights = s.read(HERE.parent/'completion-20261203/resources/training-costs.json')['fixed4']['epochs'][1]['checkpoint']
    net = f.net.Net(**cfg['model_params']).cpu()
    net.load_state_dict(s.get_pt(Path(weights['path']), weights['sha256'])['model_state_dict'])
    net.train()
    pools, enrollments, targets, samples = [], [], [], []
    class Captured(Exception):
        pass
    def capture(module, args):
        pools.append(args[0].detach())
        raise Captured()
    # Stop after the actual separation encoder and TAC have supplied the native activity input.
    preserved = copy.deepcopy(net.spk_encoder.state_dict())
    with torch.no_grad(), net.activity_head.register_forward_pre_hook(capture):
        for sid in order[:8]:
            data = ds.array_agnostic_collate_fn([train[sid]])
            mix, target, en, az, mask, xyz, _ = ds.unpack_batch(data, 'cpu')
            try:
                net(mix, None, en, az, mic_mask=mask, mic_xyz=xyz)
            except Captured:
                pass
            enrollments.append(en)
            targets.append(net._compute_oracle_activity(target, mask, pools[-1].shape[2]))
            samples.append(dict(id=sid, enrollment=s.tensor_hash(en), mixture=s.tensor_hash(mix)))
    net.spk_encoder.load_state_dict(preserved)
    pooled, enrollment, target = map(torch.cat, (pools, enrollments, targets))
    def measure(mode):
        enc = copy.deepcopy(net.spk_encoder)
        enc.train()
        x = pooled.clone().requires_grad_()
        logits, embeddings, buffers = [], [], []
        if mode == 'joint_eight':
            emb = enc(enrollment)
            embeddings.append(emb)
            logits.append(net.activity_head(x, emb))
        else:
            for i in range(8):
                worker = copy.deepcopy(net.spk_encoder) if mode == 'eight_replicas' else enc
                emb = worker(enrollment[i:i+1])
                embeddings.append(emb)
                logits.append(net.activity_head(x[i:i+1], emb))
                if i == 0:
                    buffers.append(float(worker.encoder[1].running_mean[0]))
        loss = cfg['model_params']['act_loss_weight'] * F.binary_cross_entropy_with_logits(torch.cat(logits), target)
        grad, = torch.autograd.grad(loss, x)
        running = buffers[0] if mode == 'eight_replicas' else float(enc.encoder[1].running_mean[0])
        return float(loss.detach()), grad, torch.cat(embeddings).detach(), running
    def relative(x,y):
        return float((x-y).double().norm()/x.double().norm())
    native, serial, joint = [measure(m) for m in ('eight_replicas','serial','joint_eight')]
    metrics = {}
    for name, (loss, grad, embedding, running) in zip(('eight_replicas','serial','joint_eight'), (native, serial, joint)):
        metrics[name] = dict(auxiliary_loss=loss, relative_pooled_gradient_change=relative(native[1],grad),
                             embedding_max_difference=float((embedding-native[2]).abs().max()),
                             first_bn_mean_channel_zero=running)
    assert torch.equal(native[1],serial[1]) and torch.equal(native[2],serial[2])
    assert not torch.cuda.is_initialized()
    out = dict(checkpoint=weights['sha256'], archive='9f9f2b5', epoch=0,
               first_distributed=order[:8], first_local=local[:8],
               positions_matching=sum(a==b for a,b in zip(order,local,strict=True)),
               samples=samples, results=metrics)
    s.dump(HERE/'spatex-rank-batch.json',out)
    print(json.dumps({k:out[k] for k in ('first_distributed','first_local','positions_matching','results')}))


if __name__ == '__main__':
    main()
