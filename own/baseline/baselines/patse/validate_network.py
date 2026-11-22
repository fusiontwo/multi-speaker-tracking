"""Full-size real-array forward/backward contract; never an efficacy result."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluation.io import digest
from evaluation.locata import load_recording
from .model import ReconstructionConfig, phases_from_geometry, pretrained_backbone_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folder', default='data_external/locata/dev/task1/recording2/benchmark2')
    p.add_argument('--output', default='results/logs/patse_connected_network_validation.json')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    channels = [0, 1, 2, 3]
    windows, xyz, records, metadata = load_recording(a.folder, channels)
    audio = np.ascontiguousarray(windows[:16].reshape(-1, 4))
    if len(audio) != 64000:
        raise ValueError('Require a real full four-second input')
    source = records[8]['sources'][0]
    az, el = np.deg2rad([source['azimuth_degrees'], source['elevation_degrees']])
    unit = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)], dtype='float32')
    model, backbone = pretrained_backbone_model(device=a.device, config=ReconstructionConfig())
    frequencies = torch.arange(model.win//2+1, device=a.device)*model.sample_rate/model.win
    microphones = torch.tensor(xyz, dtype=torch.float32, device=a.device)[None]
    direction = torch.tensor(unit, device=a.device)[None]
    phase = phases_from_geometry(microphones, direction, frequencies, 343.)
    opposite = phases_from_geometry(microphones, -direction, frequencies, 343.)
    x = torch.from_numpy(audio.T.copy())[None].to(a.device)
    model.eval()
    if a.device.startswith('cuda'):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    with torch.inference_mode():
        output = model(x, phase)
        counterfactual = model(x, opposite)
    if a.device.startswith('cuda'):
        torch.cuda.synchronize()
    forward_seconds = time.perf_counter()-begin
    if output.shape != (1, 64000) or not torch.isfinite(output).all():
        raise RuntimeError('Full network waveform contract failed')
    difference = float((output-counterfactual).abs().max())
    if difference == 0:
        raise RuntimeError('Target direction does not affect output')
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    begin = time.perf_counter()
    estimate = model(x, phase)
    # No time-aligned clean target is assumed for LOCATA. This objective only
    # tests differentiation; it is NOT Eq12-14 or a supervised training example.
    probe_loss = estimate.square().mean()
    probe_loss.backward()
    gradient_evidence = {}
    for name, module in model.named_children():
        params = [parameter for parameter in module.parameters() if parameter.requires_grad]
        gradients = [parameter.grad for parameter in params if parameter.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise RuntimeError('Missing/nonfinite component gradients: '+name)
        gradient_evidence[name] = dict(parameter_tensors=len(params), gradient_tensors=len(gradients),
            l1_gradient_sum=sum(float(g.abs().sum()) for g in gradients))
    optimizer.step()
    if a.device.startswith('cuda'):
        torch.cuda.synchronize()
    result = dict(status='complete_connected_PATSE_reconstruction_real_array_optimizer_contract_only',
        original_PATSE_reproduction_complete=False, dataset_metrics=None, seed=a.seed,
        input_shape=list(x.shape), output_shape=list(output.shape), ordered_original_channels=channels,
        sample_rate=16000, original_sample_rate=48000, resampling=metadata,
        target_source=source, target_doa='oracle measured direction at 2.125s, fixed for four-second software check',
        sound_speed_m_s=343., sound_speed_provenance='explicit local numerical convention, not measured',
        counterfactual='opposite target direction only tests conditioning dependence, not a real source label',
        max_counterfactual_output_difference=difference,
        objective='mean output energy, software gradient probe only, no clean target available',
        software_probe_loss=float(probe_loss.detach()), gradients=gradient_evidence,
        parameters=sum(p.numel() for p in model.parameters()),
        two_forward_seconds=forward_seconds, software_optimizer_step_seconds=time.perf_counter()-begin,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,
        torch=str(torch.__version__), device=a.device, backbone=backbone,
        waveform_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
        source_sha256={str(p):digest(p) for p in [Path(__file__),Path(__file__).with_name('model.py'),
            Path(__file__).with_name('components.py'),Path(__file__).with_name('tiger_backbone.py')]},
        input_audio_sha256=digest(Path(a.folder)/'audio_array_benchmark2.wav'))
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix('.npz'), original=audio, estimate=output.cpu().numpy(),
                        counterfactual=counterfactual.cpu().numpy(), target_phase=phase.cpu().numpy())
    result['outputs_sha256'] = digest(out.with_suffix('.npz'))
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ['status','parameters','two_forward_seconds',
        'software_optimizer_step_seconds','max_counterfactual_output_difference','peak_gpu_allocated_bytes']}), flush=True)


if __name__ == '__main__':
    main()
