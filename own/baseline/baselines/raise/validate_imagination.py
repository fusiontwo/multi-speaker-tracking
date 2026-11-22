"""Execute original Stable Audio weights at RAISE's 50 steps / CFG 7 / 5 s.

This standalone backend validation bypasses no router in a claimed RAISE run:
it is explicitly only the auditory-imagination component, without QA accuracy.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import soundfile as sf
import torch

from evaluation.io import digest
from .backends import AuditoryImagination


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='checkpoints/stable_audio_config/model_config.json')
    p.add_argument('--checkpoint', default='/dev/shm/multispeaker_raise/stable_audio/model.safetensors')
    p.add_argument('--output', default='results/metrics/raise_imagination_validation')
    p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    prompt = 'A person claps their hands in a quiet room.'
    preflight = dict(prompt=prompt, seed=a.seed, steps=50, guidance=7., duration=5.,
        checkpoint_sha256=digest(a.checkpoint), config_sha256=digest(a.config),
        source_sha256=digest('baselines/raise/backends.py'),
        weight_acquisition='results/logs/raise_stable_audio_acquisition.json',
        source_repository='vendor/stable_audio_tools',
        environment={package:importlib.metadata.version(package) for package in ['torch','torchaudio',
            'transformers','safetensors','numpy','alias-free-torch','torchsde','pytorch-lightning']},
        environment_deviation='Python 3.11; current upstream package declares Python 3.10. Actual execution is validated here.',
        gpu_processes_before=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory',
            '--format=csv'],capture_output=True,text=True,check=True).stdout,
        duration_policy='original configured 2097152 samples; seconds_total=5; keep first 220500 samples',
        original_sampler_details_unverified=True, dataset_accuracy=None, full_RAISE_complete=False)
    (out/'protocol.json').write_text(json.dumps(preflight, indent=2))
    generator = AuditoryImagination(a.config, a.checkpoint, seed=a.seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    clip = generator(prompt, steps=50, guidance=7., duration=5.)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-begin
    waveform = np.asarray(clip.samples)
    if waveform.shape != (220500, 2) or clip.sample_rate != 44100 or not np.isfinite(waveform).all():
        raise RuntimeError('Generated sample-rate/channel/duration/finiteness contract failed')
    if np.max(np.abs(waveform)) == 0:
        raise RuntimeError('Generated waveform is identically silent')
    sf.write(out/'generated.wav', waveform, 44100, subtype='FLOAT')
    result = dict(status='official_checkpoint_auditory_imagination_component_executed',
        protocol_sha256=digest(out/'protocol.json'), output_sha256=digest(out/'generated.wav'),
        output_shape=list(waveform.shape), sample_rate=44100, rms=float(np.sqrt(np.mean(waveform.astype(float)**2))),
        maximum_absolute_sample=float(np.abs(waveform).max()),
        runtime_seconds_including_model_load=elapsed, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        semantic_quality_measured=False, dataset_accuracy=None, full_RAISE_complete=False,
        cost_limitation='Other training processes may share GPU; this is not an uncontended efficiency benchmark')
    (out/'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
