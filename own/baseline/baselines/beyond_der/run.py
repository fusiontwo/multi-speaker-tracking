"""Independent waveform inference, architecture smoke validation and averaging."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from evaluation.io import read_jsonl, write_jsonl, load_audio, digest
from .data import FeatureConfig, features, targets, recording_seed
from .model import EEND, ModelConfig, decode_segments
from .losses import components, hungarian_match, objective


def load_checkpoint(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck.get('format') != 'beyond_der_reimplementation_v1':
        raise ValueError('Unsupported checkpoint: do not guess key remapping')
    if ck.get('training_steps', 0) <= 0 or ck.get('profile') == 'smoke':
        raise ValueError('Untrained/smoke weights cannot produce evaluation predictions')
    model = EEND(ModelConfig(**ck['model_config']))
    model.load_state_dict(ck['state_dict'], strict=True)
    return model.to(device).eval(), FeatureConfig(**ck['feature_config']), ck


def infer(args):
    model, feature_cfg, ck = load_checkpoint(args.checkpoint, args.device)
    activity_threshold, existence_threshold = .5, .5
    operating_point = getattr(args, 'operating_point', None)
    if operating_point:
        point = json.loads(Path(operating_point).read_text())
        if point['checkpoint_sha256'] != digest(args.checkpoint) or point['dataset'] != args.dataset:
            raise ValueError('Operating point belongs to a different checkpoint or dataset')
        activity_threshold, existence_threshold = point['activity_threshold'], point['existence_threshold']
        if not (0 < activity_threshold < 1 and 0 < existence_threshold < 1):
            raise ValueError('Invalid decision thresholds')
    sessions = [s for s in read_jsonl(args.manifest) if s['dataset'] == args.dataset and s['split'] == args.split]
    if args.session:
        sessions = [s for s in sessions if s['session'] == args.session]
    if not sessions:
        raise ValueError('No matching sessions')
    efficient = getattr(args, 'memory_efficient_attention', False)
    if efficient:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        # The MHA inference shortcut materializes all frame pairs. The SDPA kernel
        # computes the same full-context attention, retaining all keys in every query.
        torch.backends.mha.set_fastpath_enabled(False)
    checkpoint_digest = digest(args.checkpoint)
    results = []
    for s in sessions:
        recordings = [r for r in s['recordings'] if args.recording is None or r['recording'] == args.recording]
        if not recordings:
            raise ValueError('Unknown recording')
        for r in recordings:
            local_seed = recording_seed(args.seed, s['dataset'], s['session'], r['recording'])
            seed_generator = torch.Generator().manual_seed(local_seed)
            if args.device.startswith('cuda'):
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            waveform, sr = load_audio(r)
            seconds = len(waveform) / sr
            feat = features(waveform, sr, feature_cfg).to(args.device)
            del waveform
            with torch.inference_mode(), (sdpa_kernel(SDPBackend.FLASH_ATTENTION) if efficient else nullcontext()):
                output = model(feat[None], generator=seed_generator)
                count, segments = decode_segments(output, seconds,
                                                  frame_shift=feature_cfg.frame_shift/1000, activity_threshold=activity_threshold,
                                                  existence_threshold=existence_threshold)
            if args.device.startswith('cuda'):
                torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            results.append(dict(dataset=s['dataset'], session=s['session'], recording=r['recording'],
                baseline=f'beyond_der_{model.config.attractor}_{ck["profile"]}', status='completed',
                run_id=args.run_id, checkpoint_sha256=checkpoint_digest, seed=args.seed,
                recording_seed=local_seed, seed_policy='sha256-recording-v1',
                decision_thresholds=dict(activity=activity_threshold,existence=existence_threshold),
                operating_point_sha256=digest(operating_point) if operating_point else None,
                model_config=model.configuration(), feature_config=ck['feature_config'],
                profile=ck['profile'], training_provenance=ck.get('training_provenance'),
                estimated_count=count, existence_probabilities=output['existence_logits'][0].sigmoid().cpu().tolist(),
                segments=segments, runtime_seconds=elapsed, rtf=elapsed/seconds,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else None,
                flops=None, cost_scope='audio_read+feature+model+decode; excludes model load/scoring/output I/O'))
            if efficient:
                results[-1]['attention_backend'] = 'pytorch_full_context_flash_sdpa'
            write_jsonl(args.output, results)
            print(json.dumps({k: results[-1][k] for k in ('dataset','session','recording','estimated_count','rtf')}), flush=True)


def smoke(args):
    torch.manual_seed(args.seed); torch.set_num_threads(4)
    device = args.device
    rows = []
    # Full published dimensions for both heads, not a reduced substitute.
    for head in ('ta', 'eda'):
        model = EEND(ModelConfig(attractor=head)).to(device).train()
        g = torch.Generator().manual_seed(args.seed)
        x = torch.randn(1, 503, 23, device=device)
        y = torch.zeros(503, 3, device=device)
        y[10:230, 0] = 1; y[150:370, 1] = 1; y[400:490, 2] = 1
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
        if device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        start = time.perf_counter()
        output = model(x, generator=g)
        slots = hungarian_match(output['activity_logits'][0], y, list(range(y.shape[1])))
        part = components(output['activity_logits'][0], output['existence_logits'][0], y, slots, alpha=2)
        loss = objective(part, kind='hybrid' if head == 'ta' else 'baseline')
        loss.backward()
        grads = {name: bool(torch.isfinite(p.grad).all()) for name,p in model.named_parameters() if p.grad is not None}
        if not grads or not all(grads.values()):
            raise RuntimeError('Invalid gradients')
        optimizer.step(); model.eval()
        with torch.inference_mode():
            out = model(x, generator=g)
            count, segments = decode_segments(out, 5.03)
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        rows.append(dict(head=head, status='synthetic_full_architecture_optimizer_smoke_only',
            parameters=sum(p.numel() for p in model.parameters()), loss=float(loss.detach()),
            activity_shape=list(output['activity_logits'].shape), encoded_shape=list(output['encoded'].shape),
            existence_shape=list(output['existence_logits'].shape), finite_gradient_tensors=len(grads),
            seconds=time.perf_counter()-start, seed=args.seed, torch=str(torch.__version__), device=device,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
            model_config=model.configuration(), dataset_metrics=None))
        print(json.dumps(rows[-1]), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=2))


def real_smoke(args):
    """Repeatable single optimizer update on declared real training audio.

    This intentionally saves no model checkpoint or benchmark predictions.
    It verifies the real waveform/frontend/network/loss path, not convergence.
    """
    from .train import record_loss
    torch.manual_seed(args.seed); torch.set_num_threads(4)
    sessions = [s for s in read_jsonl(args.manifest)
                if s['dataset'] == args.dataset and s['session'] == args.session]
    if len(sessions) != 1 or sessions[0]['split'] != 'train':
        raise ValueError('Software optimizer validation requires one actual training session')
    session = sessions[0]
    recordings = [r for r in session['recordings']
                  if args.recording is None or r['recording'] == args.recording]
    if len(recordings) != 1:
        raise ValueError('Specify one recording explicitly when multiple devices exist')
    recording = recordings[0]
    config = json.loads(Path(args.config).read_text())
    frontend = FeatureConfig(**config['features'])
    start_sample = round(args.start * frontend.sample_rate)
    end_sample = start_sample + round(args.duration * frontend.sample_rate)
    if start_sample < 0 or end_sample <= start_sample:
        raise ValueError('Invalid sample range')
    start, end = start_sample/frontend.sample_rate, end_sample/frontend.sample_rate
    if not any(a <= start and end <= b for a, b in session['uem']):
        raise ValueError('The complete validation excerpt must be annotated')
    preprocessing_start = time.perf_counter()
    waveform, rate = load_audio(recording, start, end)
    if len(waveform) != end_sample-start_sample:
        raise ValueError('Requested excerpt extends past the recording')
    x = features(waveform, rate, frontend)
    y, speakers = targets(session['utterances'], len(x), start, frontend.frame_shift/1000)
    feature_seconds = time.perf_counter()-preprocessing_start
    model = EEND(ModelConfig(**config['model'])).to(args.device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    x, y = x.to(args.device), y.to(args.device)
    generator = torch.Generator().manual_seed(args.seed)
    if args.device.startswith('cuda'):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    loss = record_loss(model, x, y, config['training'], generator)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite loss')
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
        raise RuntimeError('Nonfinite or absent gradients')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
        config['training']['gradient_clip_norm'], error_if_nonfinite=True)
    optimizer.step()
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    row = dict(status='real_train_audio_one_optimizer_step_software_validation_only',
        dataset=session['dataset'], session=session['session'], split=session['split'],
        recording=recording['recording'], audio_paths=recording['audio_paths'],
        start=start, end=end, sample_range=[start_sample,end_sample], sample_rate=rate,
        waveform_shape=list(waveform.shape),
        decoded_waveform_sha256=hashlib.sha256(np.ascontiguousarray(waveform).tobytes()).hexdigest(),
        decoded_waveform_dtype=str(waveform.dtype), feature_shape=list(x.shape),
        speakers=speakers, speaker_count=len(speakers), loss=float(loss.detach()),
        finite_gradient_tensors=len(gradients), gradient_norm_before_clipping=float(norm),
        seed=args.seed, device=args.device, torch=str(torch.__version__),
        parameters=sum(p.numel() for p in model.parameters()),
        feature_seconds=feature_seconds, optimizer_step_seconds=time.perf_counter()-begin,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else None,
        model_config=model.configuration(), feature_config=asdict(frontend),
        training_settings=config['training'], manifest_sha256=digest(args.manifest),
        config_sha256=digest(args.config), performance_metrics=None,
        cost_scope='optimizer_step_seconds: forward/loss/backward/clip/update; feature_seconds separate; model load excluded')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)


def average(args):
    entries = json.loads(Path(args.index).read_text())
    if len(entries) < 10:
        raise ValueError('The paper requires ten validation-ranked checkpoints')
    if any(x.get('split') != 'dev' or x.get('count_mode') != 'estimated' or not np.isfinite(x['der']) for x in entries):
        raise ValueError('Rank only by held-out validation DER with estimated counts')
    chosen = sorted(entries, key=lambda x: (x['der'], x['path']))[:10]
    if len({x['path'] for x in chosen}) != 10:
        raise ValueError('Duplicate checkpoint')
    checkpoints = [torch.load(x['path'], map_location='cpu', weights_only=True) for x in chosen]
    first = checkpoints[0]
    for ck in checkpoints:
        if any(ck[k] != first[k] for k in ('model_config','feature_config','profile','training_provenance')):
            raise ValueError('Cannot average incompatible experiments')
        if set(ck['state_dict']) != set(first['state_dict']):
            raise ValueError('State keys mismatch')
    avg = {}
    for key, value in first['state_dict'].items():
        values = [ck['state_dict'][key] for ck in checkpoints]
        if any(v.shape != value.shape or v.dtype != value.dtype for v in values):
            raise ValueError('State shape/dtype mismatch')
        if value.is_floating_point():
            avg[key] = torch.stack([v.double() for v in values]).mean(0).to(value.dtype)
        else:
            # Explicit convention for BatchNorm counters, which are not weights.
            avg[key] = torch.stack(values).max(dim=0).values
    first = dict(first, state_dict=avg, averaging=[dict(x, sha256=digest(x['path'])) for x in chosen],
                 integer_buffer_policy='max; not arithmetic averaging',
                 training_steps=max(ck['training_steps'] for ck in checkpoints))
    torch.save(first, args.output)


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('smoke'); s.add_argument('--output', required=True)
    s.add_argument('--device', default='cpu'); s.add_argument('--seed', type=int, default=2026)
    s = sub.add_parser('real-smoke'); s.add_argument('--output', required=True)
    s.add_argument('--device', default='cpu'); s.add_argument('--seed', type=int, default=2026)
    s.add_argument('--manifest', default='results/manifests/sessions.jsonl')
    s.add_argument('--config', default='baselines/beyond_der/train_config.json')
    s.add_argument('--dataset', default='mcorec'); s.add_argument('--session', default='session_00')
    s.add_argument('--recording'); s.add_argument('--start', type=float, default=73.1985625)
    s.add_argument('--duration', type=float, default=30.)
    i = sub.add_parser('infer'); i.add_argument('--checkpoint', required=True)
    i.add_argument('--manifest', default='results/manifests/sessions.jsonl')
    i.add_argument('--operating-point', help='Optional checkpoint- and dataset-bound local Dev calibration JSON')
    i.add_argument('--memory-efficient-attention', action='store_true', help='Use full-context fused SDPA without the quadratic MHA inference shortcut')
    i.add_argument('--dataset', required=True); i.add_argument('--split', choices=['dev','test'], required=True)
    i.add_argument('--session'); i.add_argument('--recording'); i.add_argument('--output', required=True)
    i.add_argument('--run-id', required=True); i.add_argument('--device', default='cpu'); i.add_argument('--seed', type=int, default=2026)
    a = sub.add_parser('average'); a.add_argument('--index', required=True); a.add_argument('--output', required=True)
    args = p.parse_args()
    if hasattr(args, 'seed'):
        torch.manual_seed(args.seed); np.random.seed(args.seed)
    {'smoke': smoke, 'real-smoke': real_smoke, 'infer': infer, 'average': average}[args.command](args)


if __name__ == '__main__':
    main()
