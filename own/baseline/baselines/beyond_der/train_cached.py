"""Full-length local training with RAM features, exact restart and top-ten retention.

Uses the same model, objective, augmentation and per-recording accumulation as
train.py. Local training from scratch is explicitly NOT the paper's 80 kh
pretraining or its benchmark. Only train/dev are loaded. No test-driven stopping.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from evaluation.io import digest, read_jsonl
from evaluation.metrics import diarization
from .data import FeatureConfig, recording_seed, chunk_shuffle, load_example, training_crop
from .model import EEND, ModelConfig, decode_segments
from .train import record_loss, select_recording, validate_splits


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def retained_checkpoints(entries, keep=10):
    if keep < 10 or len({x['path'] for x in entries}) != len(entries):
        raise ValueError('At least ten distinct checkpoints required')
    if any(x['split'] != 'dev' or x['count_mode'] != 'estimated' for x in entries):
        raise ValueError('Selection requires dev DER with estimated counts')
    ranked = sorted(entries, key=lambda x: (x['der'], x['path']))
    return ranked[:keep], ranked[keep:]


def cache_examples(sessions, frontend):
    cache, evidence = [], []
    for session in sessions:
        recording = select_recording(session)
        begin = time.perf_counter()
        x, y, speakers, start, end = load_example(session, recording, frontend)
        if not torch.isfinite(x).all() or not 0 < y.shape[1] <= 8:
            raise ValueError('Invalid full-session feature/target contract')
        cache.append((x, y, speakers, start, end))
        evidence.append(dict(dataset=session['dataset'], session=session['session'],
            split=session['split'], recording=recording['recording'], start=start, end=end,
            frames=len(x), speakers=speakers, feature_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
            labels_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest(),
            feature_seconds=time.perf_counter()-begin))
    return cache, evidence


@torch.inference_mode()
def validate_cached(model, sessions, cache, frontend, device, seed):
    model.eval()
    rows = []
    for session, (x, _, _, start, end) in zip(sessions, cache, strict=True):
        recording = select_recording(session)
        generator = torch.Generator().manual_seed(recording_seed(seed, session["dataset"], session["session"], recording["recording"]))
        output = model(x[None].to(device), generator=generator)
        count, segments = decode_segments(output, end-start, frontend.frame_shift/1000)
        for segment in segments:
            segment['start'] += start
            segment['end'] += start
        rows.append(dict(dataset=session['dataset'], session=session['session'], estimated_count=count,
            **diarization(session['utterances'], segments, session['uem'], 0., False)))
    denominator = sum(r['reference_speaker_seconds'] for r in rows)
    if denominator <= 0:
        raise ValueError('Empty validation reference')
    return sum(r['miss_seconds']+r['false_alarm_seconds']+r['confusion_seconds'] for r in rows)/denominator, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', default='results/manifests/sessions.jsonl')
    p.add_argument('--datasets', nargs='+', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--initialize')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--stop-after-epoch', type=int, help='Yield the device after saving this absolute epoch')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    config = json.loads(Path(a.config).read_text())
    settings = config['training']
    if settings['epochs'] != 150 or settings['batch_size'] != 8 or settings['learning_rate'] != 1e-5:
        raise ValueError('This local protocol preserves the published 150 epochs, batch 8 and Adam lr=1e-5')
    stop_epoch = a.stop_after_epoch if a.stop_after_epoch is not None else settings['epochs']
    if not 1 <= stop_epoch <= settings['epochs']:
        p.error('Requested stop must be within the configured training schedule')
    if settings['pit_domain'] != 'first_reference_count':
        raise ValueError('This run freezes the documented EEND-TA PIT convention')
    sessions = [s for s in read_jsonl(a.manifest) if s['dataset'] in a.datasets and s['split'] in ('train','dev')]
    train = [s for s in sessions if s['split'] == 'train']
    dev = [s for s in sessions if s['split'] == 'dev']
    validate_splits(train, dev)
    outdir = Path(a.output)
    if outdir.exists() and not a.resume:
        raise FileExistsError('Use a new output or explicit resume')
    outdir.mkdir(parents=True, exist_ok=a.resume)
    frontend = FeatureConfig(**config['features'])
    model = EEND(ModelConfig(**config['model'])).to(a.device)
    initialization = None
    if a.initialize:
        ck = torch.load(a.initialize, map_location='cpu', weights_only=True)
        if ck['model_config'] != model.configuration() or ck['feature_config'] != asdict(frontend):
            raise ValueError('Initialization model/frontend mismatch')
        if ck.get('training_steps', 0) <= 0:
            raise ValueError('Initialization must be trained')
        prior = ck.get('training_settings', {})
        if settings['alpha'] == 2 and (prior.get('alpha') != 1 or prior.get('objective') != 'hybrid' or prior.get('reduction') != 'speaker'):
            raise ValueError('Alpha=2 requires speaker-hybrid alpha=1 warm start')
        model.load_state_dict(ck['state_dict'], strict=True)
        initialization = digest(a.initialize)
    elif settings['alpha'] == 2:
        raise ValueError('Alpha=2 cannot start from random parameters')
    provenance = dict(manifest_sha256=digest(a.manifest), config_sha256=digest(a.config),
        datasets=a.datasets, seed=a.seed, initialization_sha256=initialization,
        train_groups=sorted(s['leakage_group'] for s in train),
        dev_groups=sorted(s['leakage_group'] for s in dev), original_pretraining_completed=False,
        original_paper_reproduction_complete=False, profile='local_supplemental',
        record_selection='largest channel count, then lexical recording ID, one per session',
        batch_convention='per-recording forward/BN; mean loss via gradient accumulation',
        checkpoint_selection='top ten estimated-count dev DER; all 150 epochs, no early stop',
        source_sha256={str(q): digest(q) for q in [Path(__file__), Path(__file__).with_name('train.py'),
            Path(__file__).with_name('model.py'), Path(__file__).with_name('data.py'), Path(__file__).with_name('losses.py')]},
        torch=str(torch.__version__), device=a.device, threads=a.threads)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    generator = torch.Generator().manual_seed(a.seed)
    steps, first_epoch, index = 0, 0, []
    if model.config.attractor == "eda":
        provenance["validation_seed_policy"] = "sha256-recording-v1"
    if a.resume:
        ck = torch.load(outdir/'latest.pt', map_location='cpu', weights_only=True)
        if ck['training_provenance'] != provenance:
            raise ValueError('Resume protocol differs; refuse mixed experiments')
        model.load_state_dict(ck['state_dict'], strict=True)
        optimizer.load_state_dict(ck['optimizer_state'])
        generator.set_state(ck['generator_state'])
        torch.set_rng_state(ck['torch_rng_state'])
        if a.device.startswith('cuda'):
            torch.cuda.set_rng_state_all(ck['cuda_rng_states'])
        steps, first_epoch, index = ck['training_steps'], ck['epoch'], ck['retained_index']
    else:
        (outdir/'provenance.json').write_text(json.dumps(provenance, indent=2))
    train_cache, train_evidence = cache_examples(train, frontend)
    dev_cache, dev_evidence = cache_examples(dev, frontend)
    evidence = train_evidence + dev_evidence
    if a.resume:
        previous = json.loads((outdir/'feature_evidence.json').read_text())
        for old, new in zip(previous, evidence):
            if {k:v for k,v in old.items() if k != 'feature_seconds'} != {k:v for k,v in new.items() if k != 'feature_seconds'}:
                raise ValueError('Cached input changed since original run')
        if len(previous) != len(evidence):
            raise ValueError('Input cohort changed')
    else:
        (outdir/'feature_evidence.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(dict(event='features_ready', train=len(train), dev=len(dev), starting_epoch=first_epoch+1)), flush=True)
    for epoch in range(first_epoch, stop_epoch):
        model.train()
        if a.device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()
        order = torch.randperm(len(train), generator=generator).tolist()
        total_loss, begin = 0., time.perf_counter()
        redrawn = []
        for base in range(0, len(order), settings['batch_size']):
            batch = order[base:base+settings['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                x, y, _, _, _ = train_cache[i]
                x, y = chunk_shuffle(x, y, generator, settings['chunk_frames'], settings['shuffle_probability'])
                crop = round(settings['crop_seconds']*1000/frontend.frame_shift)
                session = train[i]
                x, y, drawn, start = training_crop(x, y, crop, generator, session['session'])
                if start != drawn:
                    redrawn.append(dict(session=session['session'], dataset=session['dataset'], drawn=drawn, start=start))
                y = y[:, y.any(0)]
                loss = record_loss(model, x.to(a.device), y.to(a.device), settings, generator)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                (loss/len(batch)).backward()
                total_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip_norm'], error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        der, rows = validate_cached(model, dev, dev_cache, frontend, a.device, a.seed)
        path = outdir/f'epoch_{epoch+1:03d}.pt'
        entry = dict(path=str(path), der=der, split='dev', count_mode='estimated')
        retained, dropped = retained_checkpoints(index+[entry])
        checkpoint = dict(format='beyond_der_reimplementation_v1', state_dict=model.state_dict(),
            model_config=model.configuration(), feature_config=asdict(frontend), profile='local_supplemental',
            training_steps=steps, training_provenance=provenance, training_settings=settings,
            epoch=epoch+1, validation_der=der)
        if entry in retained:
            atomic_save(checkpoint, path)
        atomic_save(dict(checkpoint, optimizer_state=optimizer.state_dict(), generator_state=generator.get_state(),
            torch_rng_state=torch.get_rng_state(), cuda_rng_states=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else [],
            retained_index=retained), outdir/'latest.pt')
        # Only evict files produced by this run after latest + retained checkpoints
        # are durable. Existing unrelated artifacts are never candidates.
        for item in dropped:
            candidate = Path(item['path'])
            if candidate.parent != outdir or not candidate.name.startswith('epoch_'):
                raise ValueError('Unsafe checkpoint eviction path')
            candidate.unlink(missing_ok=True)
        index = retained
        (outdir/'validation_index.json').write_text(json.dumps(index, indent=2))
        (outdir/f'validation_{epoch+1:03d}.json').write_text(json.dumps(rows, indent=2))
        row = dict(epoch=epoch+1, steps=steps, mean_loss=total_loss/len(train), validation_der=der,
            seconds=time.perf_counter()-begin, empty_crops_redrawn=redrawn,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None)
        with (outdir/'training.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
    if stop_epoch < settings['epochs']:
        return
    (outdir/'completion.json').write_text(json.dumps(dict(status='completed_150_epoch_local_training',
        epochs=settings['epochs'], training_steps=steps, retained_checkpoints=len(index),
        original_pretraining_completed=False, original_paper_reproduction_complete=False), indent=2))


if __name__ == '__main__':
    main()
