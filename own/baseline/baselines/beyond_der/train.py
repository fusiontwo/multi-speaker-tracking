"""Reconstruction trainer with explicit experiment provenance and split checks.

Paper-profile minibatches share normalization statistics across valid frames.
The local profile can replay the historical per-recording updates. Checkpoints
record the active normalization and gradient convention.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
import torch
from evaluation.io import read_jsonl, digest
from evaluation.metrics import diarization
from .data import FeatureConfig, recording_seed, load_example, chunk_shuffle, training_crop
from .model import EEND, ModelConfig, decode_segments
from .losses import components, hungarian_match, objective


def validate_splits(train, dev):
    if not train or not dev:
        raise ValueError('Both train and validation sets are required')
    if any(s['split'] != 'train' for s in train) or any(s['split'] != 'dev' for s in dev):
        raise ValueError('Training/validation split violation')
    for key in ('leakage_group',):
        a = {s[key] for s in train}; b = {s[key] for s in dev}
        if a & b:
            raise ValueError('Session group leakage')
    a = {str(Path(p).resolve()) for s in train for r in s['recordings'] for p in r['audio_paths']}
    b = {str(Path(p).resolve()) for s in dev for r in s['recordings'] for p in r['audio_paths']}
    if a & b:
        raise ValueError('Audio path leakage')


def select_recording(s):
    # One prespecified distant recording per meeting, never repeat annotations
    # across every device to inflate the number of independent examples.
    if not s['recordings']:
        raise ValueError('No valid recordings')
    return sorted(s['recordings'], key=lambda r: (-r['channels'], r['recording']))[0]


def record_loss(model, x, y, settings, generator):
    return loss_from_output(model, model(x[None], generator=generator), y, settings)


def loss_from_output(model, out, y, settings):
    if not 0 < y.shape[1] <= model.config.max_speakers:
        raise ValueError('No speech or speaker count exceeds configured maximum; no silent truncation')
    slots = list(range(y.shape[1])) if settings['pit_domain'] == 'first_reference_count' else list(range(model.config.max_speakers+1))
    matched = hungarian_match(out['activity_logits'][0], y, slots)
    part = components(out['activity_logits'][0], out['existence_logits'][0], y, matched,
                      alpha=settings['alpha'], beta=1., reduction=('duration' if settings['objective']=='baseline' else settings['reduction']), empty_weight=.1)
    return objective(part, settings['objective'], existence_weight=.1, gated_weight=.5)


def physical_batch_backward(model, recordings, settings, generator):
    """Each normalization layer updates once, including a variable-length final batch."""
    from .physical_batch import forward_recordings
    features, targets = zip(*recordings, strict=True)
    outputs = forward_recordings(model, features, generator)
    losses = torch.stack([loss_from_output(model, out, y, settings)
                          for out, y in zip(outputs, targets, strict=True)])
    if not torch.isfinite(losses).all():
        raise RuntimeError('Non-finite loss')
    losses.mean().backward()
    return losses.detach().sum().item()


@torch.inference_mode()
def validation(model, sessions, feature_config, device, seed):
    model.eval(); rows = []
    for s in sessions:
        recording = select_recording(s)
        generator = torch.Generator().manual_seed(recording_seed(seed, s["dataset"], s["session"], recording["recording"]))
        x, y, speakers, start, end = load_example(s, recording, feature_config)
        output = model(x[None].to(device), generator=generator)
        count, segments = decode_segments(output, end-start, feature_config.frame_shift/1000)
        for segment in segments:
            segment['start'] += start; segment['end'] += start
        metric = diarization(s['utterances'], segments, s['uem'], 0., False)
        rows.append(dict(dataset=s['dataset'], session=s['session'], estimated_count=count, **metric))
    # Use NIST pooled speaker-time DER, never an unweighted average of sessions.
    duration = sum(row['reference_speaker_seconds'] for row in rows)
    error = sum(row['miss_seconds']+row['false_alarm_seconds']+row['confusion_seconds'] for row in rows)
    if duration <= 0:
        raise ValueError('Validation has no scored reference speech')
    return error/duration, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', default='results/manifests/sessions.jsonl')
    p.add_argument('--datasets', nargs='+', required=True)
    p.add_argument('--config', required=True, help='Training/model/frontend JSON, all choices saved')
    p.add_argument('--output', required=True); p.add_argument('--initialize')
    p.add_argument('--initialize-encoder-only', action='store_true', help='EDA comparison from the shared TA encoder')
    p.add_argument('--profile', choices=['paper_finetune','local_supplemental'], required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--batch-statistics', choices=['simultaneous', 'per_recording'],
                   help='Default: simultaneous in the paper profile, historical serial BN in the local profile')
    a = p.parse_args()
    batch_statistics = a.batch_statistics or ('simultaneous' if a.profile == 'paper_finetune' else 'per_recording')
    if a.profile == 'paper_finetune' and batch_statistics != 'simultaneous':
        p.error('The paper batch must share batch-normalization statistics')
    config = json.loads(Path(a.config).read_text())
    cfg = config['training']
    if cfg['pit_domain'] not in ('first_reference_count','all_attractors'):
        raise ValueError('Explicit PIT domain required')
    if not math.isfinite(cfg['gradient_clip_norm']) or cfg['gradient_clip_norm'] <= 0:
        raise ValueError('Explicit positive gradient clipping threshold required')
    if a.profile == 'paper_finetune' and not a.initialize:
        raise ValueError('Original recipe requires the pretrained backbone; cannot train it from scratch here')
    if a.initialize_encoder_only and (not a.initialize or cfg['alpha'] == 2):
        raise ValueError('Encoder-only transfer requires initialization and cannot implement alpha=2 warm start')
    sessions = [s for s in read_jsonl(a.manifest) if s['dataset'] in a.datasets]
    train = [s for s in sessions if s['split'] == 'train']; dev = [s for s in sessions if s['split'] == 'dev']
    validate_splits(train, dev)
    random.seed(a.seed); torch.manual_seed(a.seed)
    generator = torch.Generator().manual_seed(a.seed)
    model = EEND(ModelConfig(**config['model'])).to(a.device)
    frontend = FeatureConfig(**config['features'])
    initialization = None
    if a.initialize:
        ck = torch.load(a.initialize, map_location='cpu', weights_only=True)
        if ck.get('format') != 'beyond_der_reimplementation_v1' or (not a.initialize_encoder_only and ck['model_config'] != model.configuration()):
            raise ValueError('Checkpoint format or architecture mismatch')
        if ck['feature_config'] != asdict(frontend):
            raise ValueError('Frontend mismatch')
        if a.profile == 'paper_finetune' and ck.get('training_provenance',{}).get('original_pretraining_completed') is not True:
            raise ValueError('No verified original pretraining provenance')
        if cfg['alpha'] == 2 and (ck.get('training_settings',{}).get('alpha') != 1 or
                                 ck.get('training_settings',{}).get('objective') != 'hybrid' or
                                 ck.get('training_settings',{}).get('reduction') != 'speaker'):
            raise ValueError('Final alpha=2 must warm-start from speaker-weighted hybrid alpha=1')
        if a.initialize_encoder_only:
            model.encoder.load_state_dict({k.removeprefix('encoder.'):v for k,v in ck['state_dict'].items() if k.startswith('encoder.')}, strict=True)
        else:
            model.load_state_dict(ck['state_dict'], strict=True)
        initialization = digest(a.initialize)
    elif cfg['alpha'] == 2:
        raise ValueError('alpha=2 requires the prescribed alpha=1 warm start')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    outdir = Path(a.output); outdir.mkdir(parents=True, exist_ok=False)
    provenance = dict(batch_statistics=batch_statistics, manifest_sha256=digest(a.manifest), config_sha256=digest(a.config),
        datasets=a.datasets, seed=a.seed, initialization_sha256=initialization,
        torch=str(torch.__version__), device=a.device,
        source_sha256={name: digest(Path(__file__).with_name(name)) for name in
                       ('train.py', 'data.py', 'model.py', 'losses.py', 'physical_batch.py')},
        empty_training_crop='uniform redraw among labeled windows in the same shuffled recording, using cloned RNG state',
        initialization_scope='encoder_only' if a.initialize_encoder_only else 'all_parameters',
        train_groups=sorted(s['leakage_group'] for s in train), dev_groups=sorted(s['leakage_group'] for s in dev),
        record_selection='largest channel count, then lexical recording ID, one recording per session',
        batch_convention=('simultaneous unpadded BN, mean per-record loss' if batch_statistics == 'simultaneous'
                          else 'per-recording forward/BN, average losses with gradient accumulation'),
        original_pretraining_completed=False if initialization is None else ck.get('training_provenance',{}).get('original_pretraining_completed',False))
    if model.config.attractor == "eda":
        provenance["validation_seed_policy"] = "sha256-recording-v1"
    (outdir/'provenance.json').write_text(json.dumps(provenance, indent=2))
    steps = 0; index = []
    for epoch in range(cfg['epochs']):
        model.train(); order = torch.randperm(len(train), generator=generator).tolist(); total_loss = 0.
        start_time = time.perf_counter()
        redrawn = []
        for base in range(0, len(order), cfg['batch_size']):
            batch = order[base:base+cfg['batch_size']]; optimizer.zero_grad(set_to_none=True)
            recordings = []
            for i in batch:
                s = train[i]
                # Shuffle chunks of the original recording before choosing the
                # training crop (team106 III-E), not just chunks within a crop.
                x, y, _, _, _ = load_example(s, select_recording(s), frontend)
                x, y = chunk_shuffle(x, y, generator, cfg['chunk_frames'], cfg['shuffle_probability'])
                crop_frames = round(cfg['crop_seconds']*1000/frontend.frame_shift)
                x, y, drawn, start = training_crop(x, y, crop_frames, generator, s['session'])
                if start != drawn:
                    redrawn.append(dict(session=s['session'], dataset=s['dataset'], drawn=drawn, start=start))
                keep = y.any(0); y = y[:, keep]
                x, y = x.to(a.device), y.to(a.device)
                if batch_statistics == 'simultaneous':
                    recordings.append((x, y))
                    continue
                loss = record_loss(model, x, y, cfg, generator)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss')
                (loss/len(batch)).backward(); total_loss += float(loss.detach())
            if recordings:
                total_loss += physical_batch_backward(model, recordings, cfg, generator)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip_norm'], error_if_nonfinite=True)
            optimizer.step(); steps += 1
        der, rows = validation(model, dev, frontend, a.device, a.seed)
        path = outdir/f'epoch_{epoch+1:03d}.pt'
        torch.save(dict(format='beyond_der_reimplementation_v1', state_dict=model.state_dict(),
            model_config=model.configuration(), feature_config=asdict(frontend), profile=a.profile,
            training_steps=steps, training_provenance=provenance, training_settings=cfg,
            epoch=epoch+1, validation_der=der, optimizer_state=optimizer.state_dict(),
            generator_state=generator.get_state(), torch_rng_state=torch.get_rng_state(),
            cuda_rng_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []), path)
        index.append(dict(path=str(path), der=der, split='dev', count_mode='estimated'))
        (outdir/'validation_index.json').write_text(json.dumps(index, indent=2))
        (outdir/f'validation_{epoch+1:03d}.json').write_text(json.dumps(rows, indent=2))
        with (outdir/'training.jsonl').open('a') as f:
            row = dict(epoch=epoch+1, steps=steps, mean_loss=total_loss/len(train), validation_der=der,
                       seconds=time.perf_counter()-start_time, empty_crops_redrawn=redrawn)
            f.write(json.dumps(row)+'\n'); print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
