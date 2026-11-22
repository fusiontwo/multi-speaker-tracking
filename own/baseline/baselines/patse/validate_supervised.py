"""Full Eq12-14/optimizer/resume contract on explicitly synthetic plane waves.

No source labels are invented for a real recording. This deterministic physics
fixture is software verification, never training evidence or a research result.
"""
from .training import configure, objective, train_batch, rng_state, restore_rng, atomic_save, source_hashes, upstream_disconnected_parameters

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluation.io import digest
from .model import pretrained_backbone_model
from .supervised_inference import load_supervised


def fixture(samples=64000):
    rate = 16000; speed = 343.
    xyz = np.array([[.032, 0, 0], [0, .032, 0], [-.032, 0, 0], [0, -.032, 0]], dtype=np.float32)
    t = np.arange(samples, dtype=np.float64)/rate
    def signal(times):
        envelope = np.where((times > .5) & (times < 2.5), np.sin(np.pi*(times-.5)/2)**2, 0.)
        return .1*envelope*(np.sin(2*np.pi*(193*times+17*times**2)) + .4*np.sin(2*np.pi*547*times))
    target = np.stack([signal(t+r[0]/speed) for r in xyz])
    interferer = np.stack([.05*np.sin(2*np.pi*331*(t+r[1]/speed)) for r in xyz])
    return dict(mixture=torch.from_numpy((target+interferer).astype(np.float32))[None],
        reference=torch.from_numpy(target[0].astype(np.float32))[None],
        silent_mask=torch.from_numpy(target[0] == 0)[None],
        microphones_m=torch.from_numpy(xyz)[None], source_direction=torch.tensor([[1., 0., 0.]]),
        sound_speed_m_s=torch.tensor([speed]), sample_rate=torch.tensor([rate]))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda'); a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=False)
    configure(2026); batch = fixture(); model, backbone = pretrained_backbone_model(device=a.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    config = json.loads(json.dumps(model.configuration()))
    if a.device.startswith('cuda'):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter(); model.train()
    initial = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    first = train_batch(model, optimizer, batch, 1e-8, 5., a.device)
    changed = sum(not torch.equal(initial[k], v.detach().cpu()) for k, v in model.named_parameters())
    assert changed > 0
    path = out/'contract_resume.pt'
    atomic_save(dict(kind='patse_synthetic_supervised_contract', config=config,
        state_dict=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state(),
        original_paper_reproduction=False), path)
    restored, saved = load_supervised(path, a.device, allow_contract=True)
    resumed_optimizer = torch.optim.Adam(restored.parameters(), lr=5e-4)
    resumed_optimizer.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng']); model.train()
    expected = train_batch(model, optimizer, batch, 1e-8, 5., a.device)
    restore_rng(saved['rng']); restored.train()
    actual = train_batch(restored, resumed_optimizer, batch, 1e-8, 5., a.device)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-5, atol=1e-6)
    bitwise_equal = expected == actual
    maximum_parameter_difference = 0.
    for key, value in model.state_dict().items():
        other = restored.state_dict()[key]
        torch.testing.assert_close(value, other, rtol=1e-4, atol=1e-6, msg=key)
        bitwise_equal = bitwise_equal and torch.equal(value, other)
        maximum_parameter_difference = max(maximum_parameter_difference, float((value-other).abs().max()))
    model.eval(); restored.eval()
    with torch.inference_mode():
        loss, output = objective(model, batch, 1e-8, a.device)
        resumed_loss, resumed_output = objective(restored, batch, 1e-8, a.device)
    torch.testing.assert_close(loss, resumed_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(output, resumed_output, rtol=1e-4, atol=1e-6)
    if a.device.startswith('cuda'): torch.cuda.synchronize()
    np.savez_compressed(out/'software_fixture.npz', **{k: v.numpy() for k, v in batch.items()})
    # Saved state is deliberately before the exact resume comparison update.
    # No output audio is exported as trained extraction or baseline evidence.
    result = dict(status='completed_full_synthetic_supervised_software_contract',
        purpose='analytic plane-wave fixture only, not speech, not a dataset experiment',
        real_recordings_used=False, dataset_metrics=None, parameters=sum(p.numel() for p in model.parameters()),
        input_shape=list(batch['mixture'].shape), output_shape=list(output.shape),
        epsilon=1e-8, alpha=.005, learning_rate=5e-4, clip_norm=5., seed=2026,
        loss_reduction='mean per-example Eqs12-14; explicit reconstruction choice',
        first_update=first, exact_resume_next_update=actual, changed_parameter_tensors=changed,
        all_connected_parameter_gradients_checked=True, dropout_rng_restored=True,
        upstream_disconnected_parameters=sorted(upstream_disconnected_parameters(model)),
        optimizer_resume_next_update_bitwise_equal=bitwise_equal,
        resume_max_parameter_absolute_difference=maximum_parameter_difference,
        resume_tolerance=dict(parameter_rtol=1e-4, parameter_atol=1e-6, loss_rtol=1e-5, loss_atol=1e-6),
        nondeterminism='Unchanged TIGER adaptive_avg_pool2d and memory-efficient attention CUDA backward warnings retained',
        elapsed_seconds=time.perf_counter()-begin,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,
        source_hashes=source_hashes(), checkpoint_sha256=digest(path),
        fixture_sha256=digest(out/'software_fixture.npz'), backbone=backbone,
        original_paper_reproduction=False,
        limitations=['No real aligned speech/DOA supervision was available; this fixture supplies no scientific evidence',
            'Full original 50h/6h simulation, supervised optimization and held-out evaluation remain unexecuted'])
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ['status', 'parameters', 'elapsed_seconds', 'peak_gpu_allocated_bytes']}), flush=True)


if __name__ == '__main__': main()
