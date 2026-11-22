"""Complete supervised PT+FT optimization of the connected PATSE reconstruction.

The paper specifies LR 5e-4 and alpha .005. Optimizer, batch size, epsilon,
gradient clipping, epoch budget and batch reduction are required explicit
choices because author values are unavailable. No such choice is attributed
to the paper. Checkpoint selection uses declared dev loss, never test labels.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.io import digest
from .components import activity_aware_loss
from .model import pretrained_backbone_model, phases_from_geometry
from .training_data import SupervisedDataset


def configure(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.set_num_threads(4)
    # The unchanged TIGER adaptive_avg_pool2d CUDA backward uses atomics.
    # Keep the original operation and expose its warning instead of replacing
    # it or claiming bitwise reproducibility that the backend cannot provide.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state():
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=[n[0], n[1].tolist(), *n[2:]],
        torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python']); n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch']); torch.cuda.set_rng_state_all(state['cuda'])


def atomic_save(value, path):
    path = Path(path); temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, temporary); os.replace(temporary, path)


def objective(model, batch, epsilon, device):
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('An explicit positive finite loss epsilon is required')
    batch = {k: v.to(device) for k, v in batch.items()}
    frequencies = torch.arange(model.win//2+1, device=device)*model.sample_rate/model.win
    phases = torch.cat([phases_from_geometry(
        xyz[None].float(), direction[None].float(), frequencies, float(speed))
        for xyz, direction, speed in zip(batch['microphones_m'], batch['source_direction'], batch['sound_speed_m_s'])])
    prediction = model(batch['mixture'], phases)
    # Explicit local mean of per-example Eq12-14, NOT energy pooled over batch.
    values = torch.stack([activity_aware_loss(y, reference, mask, epsilon, alpha=.005)
        for y, reference, mask in zip(prediction, batch['reference'], batch['silent_mask'])])
    if not torch.isfinite(values).all():
        raise FloatingPointError('Nonfinite supervised Eq12-14')
    return values.mean(), prediction


def train_batch(model, optimizer, batch, epsilon, clip_norm, device):
    optimizer.zero_grad(set_to_none=True)
    loss, _ = objective(model, batch, epsilon, device)
    loss.backward()
    allowed_missing = upstream_disconnected_parameters(model)
    missing = {name for name, parameter in model.named_parameters() if parameter.grad is None}
    if missing != allowed_missing:
        raise FloatingPointError('Unexpected disconnected parameters: '+str(missing ^ allowed_missing))
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError('Nonfinite connected-network gradient: '+name)
    if clip_norm is not None:
        if clip_norm <= 0 or not np.isfinite(clip_norm):
            raise ValueError('Declare positive clip norm, or explicitly disable clipping')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
    else:
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
    optimizer.step()
    return dict(loss=float(loss.detach()), gradient_norm_before_clip=float(norm),
        upstream_disconnected_parameter_tensors=len(missing))


def upstream_disconnected_parameters(model):
    """The author UConvBlock computes x_fused[-1] but never consumes it.

    Keep its weights and code unchanged. All other parameters MUST receive a
    finite gradient. This exact structural exception is not a blanket skip.
    See vendor/tiger/look2hear/models/tiger.py:313-326.
    """
    names = set()
    for name, module in model.named_modules():
        if type(module).__name__ == 'UConvBlock' and type(module).__module__ == 'patse_tiger_upstream.models.tiger':
            prefix = name+'.loc_glo_fus.'+str(module.depth-1)+'.'
            names.update(prefix+key for key, _ in module.loc_glo_fus[-1].named_parameters())
    return names


def source_hashes():
    paths = list(Path(__file__).parent.glob('*.py'))
    paths += list(Path('vendor/tiger/look2hear/models').glob('tiger.py'))
    paths += list(Path('vendor/tiger/look2hear/layers').glob('*.py'))
    return {str(p): digest(p) for p in sorted(paths)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True); p.add_argument('--output', required=True)
    p.add_argument('--backbone', default='checkpoints/tiger'); p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, required=True); p.add_argument('--batch-size', type=int, required=True)
    p.add_argument('--samples', type=int, required=True); p.add_argument('--epsilon', type=float, required=True)
    p.add_argument('--optimizer', choices=['Adam'], required=True)
    clipping = p.add_mutually_exclusive_group(required=True)
    clipping.add_argument('--clip-norm', type=float); clipping.add_argument('--no-clip', action='store_true')
    p.add_argument('--batch-reduction', choices=['mean_per_example'], required=True)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.samples < 1:
        raise ValueError('Positive explicit training dimensions required')
    configure(a.seed)
    # Validate every supervision file and split before allocating the model.
    train = SupervisedDataset(a.manifest, 'train', sample_rate=16000, samples=a.samples)
    dev = SupervisedDataset(a.manifest, 'dev', sample_rate=16000, samples=a.samples)
    model, backbone = pretrained_backbone_model(a.backbone, a.device)
    if model.sample_rate != 16000:
        raise ValueError('Original configured 16 kHz input required')
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=a.resume)
    # JSON canonicalization resolves dataclass tuples without changing config.
    protocol = json.loads(json.dumps(dict(manifest_sha256=digest(a.manifest),
        source_hashes=source_hashes(), model=model.configuration(), backbone=backbone,
        seed=a.seed, batch_size=a.batch_size, samples=a.samples, epochs=a.epochs,
        optimizer=a.optimizer, learning_rate=5e-4, alpha=.005, epsilon=a.epsilon,
        clip_norm=a.clip_norm, batch_reduction=a.batch_reduction,
        selection='minimum mean per-example dev loss', scheduler=None,
        deterministic_algorithms_requested=True, deterministic_warn_only=True,
        known_nondeterminism=['original TIGER adaptive_avg_pool2d CUDA backward uses atomics',
            'PyTorch memory-efficient attention backward under warn_only determinism'],
        upstream_disconnected_parameters=sorted(upstream_disconnected_parameters(model)),
        cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
        training_examples=len(train), dev_examples=len(dev),
        unconfirmed_choices=['Adam with PyTorch default betas/epsilon and zero weight decay',
            'CLI batch size, sample length, epsilon, clipping, seed and epoch count',
            'per-example mean loss, fixed LR, minimum dev-loss checkpoint selection',
            'speaker/session/utterance/room-disjoint manifest policy',
            'ReconstructionConfig spatial attention, MCFF and decoder details'],
        original_paper_reproduction=False)))
    first, best, updates = 1, float('inf'), 0
    if a.resume:
        if json.loads((out/'protocol.json').read_text()) != protocol:
            raise ValueError('Resume source/manifest/config changed')
        saved = torch.load(out/'latest.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(saved['state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer']); restore_rng(saved['rng'])
        first, best, updates = saved['epoch']+1, saved['best_dev_loss'], saved['updates']
        trace = out/'training.jsonl'
        rows = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        if [row['epoch'] for row in rows] == list(range(1, saved['epoch'])):
            with trace.open('a') as stream: stream.write(json.dumps(saved['last_row'])+'\n')
            rows.append(saved['last_row'])
        if [row['epoch'] for row in rows] != list(range(1, saved['epoch']+1)):
            raise ValueError('Checkpoint/journal mismatch; preserve interrupted run for inspection')
    else:
        (out/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    for epoch in range(first, a.epochs+1):
        start = time.perf_counter(); model.train(); total = 0.; count = 0
        generator = torch.Generator().manual_seed(a.seed+epoch)
        loader = DataLoader(train, batch_size=a.batch_size, shuffle=True, generator=generator, num_workers=0)
        for batch in loader:
            row = train_batch(model, optimizer, batch, a.epsilon, a.clip_norm, a.device)
            n = len(batch['mixture']); total += row['loss']*n; count += n; updates += 1
        model.eval(); val_sum = 0.; val_count = 0
        with torch.inference_mode():
            for batch in DataLoader(dev, batch_size=a.batch_size, num_workers=0):
                loss, _ = objective(model, batch, a.epsilon, a.device)
                n = len(batch['mixture']); val_sum += float(loss)*n; val_count += n
        value = val_sum/val_count
        if value < best:
            best = value
            atomic_save(dict(kind='patse_supervised_dev_best', epoch=epoch, config=protocol['model'],
                state_dict=model.state_dict(), protocol_sha256=digest(out/'protocol.json'),
                original_paper_reproduction=False), out/'best.pt')
        row = dict(epoch=epoch, updates=updates, train_examples=count, dev_examples=val_count,
            mean_train_loss=total/count, mean_dev_loss=value, best_dev_loss=best,
            elapsed_seconds=time.perf_counter()-start)
        atomic_save(dict(kind='patse_supervised_resume', epoch=epoch, updates=updates,
            config=protocol['model'], state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
            rng=rng_state(), best_dev_loss=best, last_row=row,
            protocol_sha256=digest(out/'protocol.json')), out/'latest.pt')
        with (out/'training.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
    (out/'completion.json').write_text(json.dumps(dict(status='completed_declared_supervised_budget',
        epochs=a.epochs, updates=updates, checkpoint_sha256=digest(out/'best.pt'),
        original_paper_reproduction=False), indent=2)+'\n')


if __name__ == '__main__':
    main()
