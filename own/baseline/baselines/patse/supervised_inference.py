"""Strict trained PATSE checkpoint and target-preserving long-form inference."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from evaluation.io import digest
from .model import ReconstructionConfig, pretrained_backbone_model, phases_from_geometry
from .session_inference import extract_session


def load_supervised(path, device, *, allow_contract=False):
    item = torch.load(path, map_location='cpu', weights_only=True)
    kinds = {'patse_supervised_dev_best', 'patse_supervised_resume', 'patse_room_training_inference'}
    if allow_contract:
        kinds.add('patse_synthetic_supervised_contract')
    if item.get('kind') not in kinds:
        raise ValueError('A trained supervised checkpoint is required; software fixtures are not baselines')
    config = ReconstructionConfig(**item['config']['reconstruction'])
    model, _ = pretrained_backbone_model(device=device, config=config)
    if json.loads(json.dumps(model.configuration())) != item['config']:
        raise ValueError('Checkpoint/backbone architecture mismatch')
    model.load_state_dict(item['state_dict'], strict=True)
    return model.eval(), item


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True); p.add_argument('--input', required=True)
    p.add_argument('--conditioning', required=True); p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda'); a = p.parse_args()
    metadata = json.loads(Path(a.conditioning).read_text())
    for field in ('geometry_provenance', 'target_direction_provenance', 'conditioning_kind'):
        if not metadata.get(field): raise ValueError('Verified conditioning provenance required: '+field)
    if metadata['conditioning_kind'] not in ('oracle', 'estimated'):
        raise ValueError('Distinguish oracle and estimated directions explicitly')
    waveform, rate = sf.read(a.input, dtype='float32', always_2d=True)
    if rate != 16000 or waveform.shape[1] != 4:
        raise ValueError('Original four ordered channels at 16 kHz required; no implicit resampling')
    coordinates = torch.as_tensor(metadata['ordered_microphones_m'], device=a.device, dtype=torch.float32)
    if coordinates.shape != (4, 3): raise ValueError('Exact input channel-to-coordinate order required')
    if not metadata.get('targets'): raise ValueError('No supplied target directions')
    ids = [target['id'] for target in metadata['targets']]
    if len(set(ids)) != len(ids): raise ValueError('Duplicate target identity')
    model, _ = load_supervised(a.checkpoint, a.device)
    frequencies = torch.arange(model.win//2+1, device=a.device)*rate/model.win
    phases = torch.cat([phases_from_geometry(coordinates[None],
        torch.as_tensor(target['unit_direction'], device=a.device, dtype=torch.float32)[None],
        frequencies, metadata['sound_speed_m_s']) for target in metadata['targets']])
    out = Path(a.output); out.mkdir(parents=True, exist_ok=False)
    if a.device.startswith('cuda'):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    streams, chunks = extract_session(model, torch.from_numpy(waveform.T.copy()).to(a.device), phases,
        seam_policy='midpoint_cut_with_zero_tail_padding')
    if a.device.startswith('cuda'): torch.cuda.synchronize()
    elapsed = time.perf_counter()-begin
    files = []
    for i, (identity, stream) in enumerate(zip(ids, streams)):
        path = out/f'target_{i:03d}.wav'; sf.write(path, stream.cpu().numpy(), rate, subtype='FLOAT')
        files.append(dict(target_id=identity, path=str(path), sha256=digest(path)))
    result = dict(input_sha256=digest(a.input), checkpoint_sha256=digest(a.checkpoint),
        conditioning_sha256=digest(a.conditioning), conditioning=metadata, output=files,
        inference_seconds=elapsed, rtf=elapsed/(len(waveform)/rate), sample_rate=rate,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,
        sample_count=len(waveform), chunks=chunks, original_paper_reproduction=False)
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__': main()
