"""Full source-corpus supervised training with durable, exact mid-epoch resume.

This is a disclosed reconstruction, not a claim of recovered author hyperparameters.
No test annotations enter training or checkpoint selection.
"""
from .runtime import ROOT, activate
activate()
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import time

import numpy as np
import torch
from data_loaders.utils.collate_func import default_collate_func
from data_loaders.utils.my_distributed_sampler import MyDistributedSampler
from evaluation.io import digest
from evaluation.validation_contract import require_session0_asr
from .streaming_data import datasets
from .system import SpatialSystem, paper_config
from .training import atomic_save, checkpoint_average, rng_state, restore_rng, train_batch


def json_save(path, value):
    path = Path(path); temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


def compact_validation(result_path):
    """Retain all text predictions/logs; discard only regenerable new-run intermediates."""
    out = result_path.with_suffix('')
    receipt = out/'intermediate_retention.json'
    if receipt.exists():
        return
    result = json.loads(result_path.read_text()); require_session0_asr(result)
    # Explicit allowlist under this completed evaluation; never touch input data.
    files = list((out/'waveforms').glob('*.wav')) + [out/'asr'/name for name in
        ['lat.ark', 'rescored.ark', 'G.projected.fst']]
    rows = [dict(path=str(p), bytes=p.stat().st_size, sha256=digest(p)) for p in files if p.exists()]
    json_save(receipt, dict(policy='Discard regenerable WAV/lattice intermediates after complete scoring; '
        'retain all 33 transcript grids, hypotheses, selected per-utterance predictions, inputs, logs and hashes',
        checkpoint_sha256=result['checkpoint_sha256'], files=rows))
    for row in rows:
        Path(row['path']).unlink()


def validate(checkpoint, output, asr_device):
    if not output.exists():
        run = output.with_suffix('')
        if run.exists():
            # A previous failed evaluation is preserved for inspection, never scored.
            run.rename(run.with_name(run.name+f'.interrupted_{time.time_ns()}'))
        command = [str(ROOT/'.venv-gpu/bin/python'), '-m', 'baselines.spatialnet.validate_asr',
            '--checkpoint', str(checkpoint.resolve()), '--output', str(output.resolve()),
            '--selection-policy', 'corrected_dev_min', '--asr-device', asr_device]
        with output.with_suffix('.log').open('w') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    result = json.loads(output.read_text()); require_session0_asr(result)
    if result['checkpoint_sha256'] != digest(checkpoint):
        raise ValueError('Validation checkpoint mismatch')
    compact_validation(output)
    return result['word_errors']/result['reference_words']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', default='configs/spatialnet_streaming_original.json')
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--size', choices=['small','large'], default='small')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--asr-device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--checkpoint-every', type=int, default=100)
    a = p.parse_args()
    if a.epochs < 10 or a.checkpoint_every < 1:
        raise ValueError('Full recipe requires >=10 epochs and durable checkpointing')
    proof = json.loads(Path('results/logs/spatialnet_streaming_validation.json').read_text())
    if proof['status'] != 'verified_full_source_streaming_transport_and_original_mixer' or proof['config_sha256'] != digest(a.assets):
        raise ValueError('Run original simulator parity validation first')
    for name, sha in proof['source_hashes'].items():
        if digest(name) != sha:
            raise ValueError('Validated streaming source changed: '+name)
    out = Path(a.output)
    if a.resume:
        if not out.is_dir(): raise FileNotFoundError(out)
    else:
        out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    assets = json.loads(Path(a.assets).read_text())
    train, dev, audit = datasets(assets)
    config = paper_config(a.size, True)
    sources = [__file__, 'baselines/spatialnet/streaming_data.py', 'baselines/spatialnet/training.py',
        'baselines/spatialnet/system.py', 'baselines/spatialnet/continuous.py',
        'baselines/spatialnet/validate_asr.py', 'evaluation/libricss_original_asr.py',
        'vendor/nbss/data_loaders/libricss.py', 'vendor/nbss/generate_rirs.py',
        'vendor/nbss/models/arch/SpatialNet.py', 'vendor/nbss/models/io/loss.py']
    protocol = dict(profile='full_original_source_corpus_disclosed_reconstruction', config=config,
        sources={str(Path(s).resolve()):digest(s) for s in sources},
        assets_sha256=digest(a.assets), parity_sha256=digest('results/logs/spatialnet_streaming_validation.json'),
        epochs=a.epochs, seed=a.seed, batch_size=2, mixtures_per_epoch=20000,
        updates_per_epoch=10000, optimizer='Adam', learning_rate=.001, decay=.99, clip_norm=5.,
        validation='All 544 original LibriCSS session0 utterances and original BLSTM/Kaldi; corrected dev minimum grid',
        asr_device=a.asr_device, checkpoint_every=a.checkpoint_every,
        reconstruction_choices=assets['reconstruction_choices'], original_paper_reproduction=False,
        gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
        gpurir_commit=subprocess.check_output(['git','-C','vendor/gpuRIR','rev-parse','HEAD'], text=True).strip())
    if a.resume:
        if json.loads((out/'protocol.json').read_text()) != protocol or json.loads((out/'asset_audit.json').read_text()) != audit:
            raise ValueError('Resume protocol/assets changed')
    else:
        json_save(out/'protocol.json', protocol); json_save(out/'asset_audit.json', audit)
    model = SpatialSystem(config).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.99)
    epoch = 1; next_batch = 0; updates = 0; loss_sum = 0.; best_epoch = None; best_metric = float('inf')
    if a.resume:
        saved = torch.load(out/'latest.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(saved['state_dict'], strict=True); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); restore_rng(saved['rng'])
        epoch, next_batch, updates = saved['epoch'], saved['next_batch'], saved['updates']
        loss_sum, best_epoch, best_metric = saved['loss_sum'], saved['best_epoch'], saved['best_metric']
    stop = False
    def request_stop(signum, frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    started = time.time()
    def checkpoint():
        atomic_save(dict(epoch=epoch, next_batch=next_batch, updates=updates, loss_sum=loss_sum,
            best_epoch=best_epoch, best_metric=best_metric, state_dict=model.state_dict(),
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng_state(),
            protocol_sha256=digest(out/'protocol.json')), out/'latest.pt')
    def status(stage, **extra):
        value = dict(status=stage, pid=os.getpid(), time_unix=time.time(), epoch=epoch,
            completed_updates=updates, next_batch=next_batch, planned_epochs=a.epochs,
            planned_updates=a.epochs*10000, best_epoch=best_epoch,
            full_training_completed=False, original_paper_reproduction=False, **extra)
        json_save(out/'status.json', value)
        print(json.dumps(value), flush=True)
    sampler = MyDistributedSampler(train, seed=a.seed, shuffle=True)
    # Downloads alone run in threads; original RIR generation and model run on the main GPU thread.
    executor = ThreadPoolExecutor(2)
    def prefetch(items):
        indices = []
        for _, seed in items:
            indices.extend(train.uttrs.selected_indices(seed))
        train.uttrs.prepare(indices)
        with ThreadPoolExecutor(4) as downloads:
            list(downloads.map(train.uttrs.fetch, sorted(set(indices))))
    try:
        if not a.resume: checkpoint()
        while epoch <= a.epochs:
            sampler.set_epoch(epoch-1)
            items = list(iter(sampler))
            batches = [items[i:i+2] for i in range(0,len(items),2)]
            assert len(batches) == 10000
            pending = {}
            chunk_size = 16
            first_chunk = next_batch//chunk_size
            chunk_count = (len(batches)+chunk_size-1)//chunk_size
            def submit(chunk):
                selected = [item for batch in batches[chunk*chunk_size:(chunk+1)*chunk_size] for item in batch]
                pending[chunk] = executor.submit(prefetch, selected)
            for chunk in range(first_chunk, min(first_chunk+2, chunk_count)):
                submit(chunk)
            model.train(); status('training')
            for b in range(next_batch, len(batches)):
                if stop:
                    checkpoint(); status('stopped_with_checkpoint'); return
                if b == next_batch or b % chunk_size == 0:
                    chunk = b//chunk_size
                    if chunk in pending:
                        pending.pop(chunk).result()
                        if chunk+2 < chunk_count: submit(chunk+2)
                begin = time.perf_counter()
                x, y, metadata = default_collate_func([train[item] for item in batches[b]])
                row = train_batch(model, optimizer, x, y[:,:,config['reference']], 'cuda')
                loss_sum += row['loss']; next_batch = b+1; updates += 1
                if updates % a.checkpoint_every == 0: checkpoint()
                if updates == 1 or updates % 20 == 0:
                    live = dict(update=updates, epoch=epoch, batch=next_batch,
                        mean_epoch_loss=loss_sum/next_batch, last_batch=row,
                        batch_seconds=time.perf_counter()-begin, wall_seconds=time.time()-started,
                        peak_torch_bytes=torch.cuda.max_memory_allocated(),
                        mixtures=[dict(index=i, seed=s) for i,s in batches[b]])
                    with (out/'progress.jsonl').open('a') as stream: stream.write(json.dumps(live)+'\n')
                    status('training', mean_epoch_loss=live['mean_epoch_loss'], last_batch_seconds=live['batch_seconds'])
            checkpoint()
            path = out/f'epoch_{epoch:03d}.pt'
            if not path.exists():
                atomic_save(dict(kind='spatialnet_supervised_epoch', epoch=epoch, config=config,
                    state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    protocol_sha256=digest(out/'protocol.json'), original_paper_reproduction=False), path)
            status('validating_all_session0_utterances')
            torch.cuda.empty_cache()
            metric = validate(path, out/f'validation_{epoch:03d}.json', a.asr_device)
            if metric < best_metric: best_metric, best_epoch = metric, epoch
            record = dict(epoch=epoch, updates=updates, mean_training_loss=loss_sum/10000,
                validation_WER=metric, best_epoch=best_epoch, checkpoint_sha256=digest(path),
                learning_rate=optimizer.param_groups[0]['lr'])
            json_save(out/f'epoch_{epoch:03d}.json', record)
            scheduler.step()
            keep = set(range(max(1,epoch-9),epoch+1)) | set(range(max(1,best_epoch-9),best_epoch+1))
            for old in out.glob('epoch_*.pt'):
                if int(old.stem.split('_')[-1]) not in keep: old.unlink()
            epoch += 1; next_batch = 0; loss_sum = 0.; checkpoint()
        if best_epoch < 10:
            raise RuntimeError('Best epoch precedes 10 trailing checkpoints; paper edge case is unpublished')
        paths = [out/f'epoch_{e:03d}.pt' for e in range(best_epoch-9,best_epoch+1)]
        state = checkpoint_average(paths, config)
        atomic_save(dict(kind='spatialnet_averaged', config=config, state_dict=state,
            averaging='ten consecutive epochs ending at best session0 WER epoch',
            checkpoint_hashes={str(p):digest(p) for p in paths},
            protocol_sha256=digest(out/'protocol.json'), original_paper_reproduction=False), out/'averaged.pt')
        json_save(out/'completion.json', dict(status='completed_full_source_training_budget',
            epochs=a.epochs, updates=updates, best_epoch=best_epoch,
            checkpoint_sha256=digest(out/'averaged.pt'), original_paper_reproduction=False,
            held_out_test_evaluation_completed=False))
        status('completed_training_budget_evaluation_pending')
    except BaseException as exc:
        # The last durable checkpoint is the only trusted resumption point.
        status('failed', error_type=type(exc).__name__, error=str(exc),
            resume_checkpoint=str(out/'latest.pt'))
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    main()
