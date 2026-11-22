"""Full source-corpus supervised training with durable, exact mid-epoch resume.

This is a disclosed reconstruction, not a claim of recovered author hyperparameters.
No test annotations enter training or checkpoint selection.
"""
from .runtime import ROOT, activate
activate()
import argparse
import fcntl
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
    p.add_argument('--continue-from',type=Path,help='Start a separate SHA-verified source-transport continuation from a frozen run')
    p.add_argument('--stop-after-update',type=int,help='Save a resumable milestone while retaining the full training schedule')
    p.add_argument('--stop-after-epoch',type=int,help='Stop after native development validation and scheduler checkpointing for this epoch')
    p.add_argument('--asr-device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--checkpoint-every', type=int, default=100)
    a = p.parse_args()
    if a.stop_after_epoch is not None and (not 1 <= a.stop_after_epoch <= a.epochs or a.stop_after_update is not None):
        p.error('Choose one stopping boundary within the configured schedule')
    if a.epochs < 10 or a.checkpoint_every < 1:
        raise ValueError('Full recipe requires >=10 epochs and durable checkpointing')
    out = Path(a.output)
    assets = json.loads(Path(a.assets).read_text())
    verified=assets.get('verified_readthrough',False)
    if a.continue_from and (not verified or a.continue_from.resolve()==out.resolve()):
        raise ValueError('A verified continuation requires a distinct output and transport')
    if a.continue_from and (out/'protocol.json').exists():
        a.resume=True
    initial_proof='spatialnet_recovered_mixer_parity.json' if verified else 'spatialnet_streaming_validation.json'
    proof_path = out/'input_validation.json' if a.resume else Path('results/logs')/initial_proof
    proof = json.loads(proof_path.read_text())
    if proof['status'] != 'verified_full_source_streaming_transport_and_original_mixer' or proof['config_sha256'] != digest(a.assets):
        raise ValueError('Run original simulator parity validation first')
    for name, sha in proof['source_hashes'].items():
        if digest(name) != sha:
            raise ValueError('Validated streaming source changed: '+name)
    if a.resume:
        if not out.is_dir(): raise FileNotFoundError(out)
    else:
        if a.continue_from and out.exists() and any(p.name not in ('training.lock','input_validation.json') for p in out.iterdir()):
            raise ValueError('Incomplete continuation contains unrecognized outputs')
        out.mkdir(parents=True, exist_ok=bool(a.continue_from))
        shutil.copy2(proof_path, out/'input_validation.json')
    writer_lock=(out/'training.lock').open('a')
    fcntl.flock(writer_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    assets = json.loads(Path(a.assets).read_text())
    # Fail before any optimizer work if the original validation backend disappeared.
    asr_receipt = json.loads(Path('results/logs/libricss_original_asr_acquisition.json').read_text())
    asr_root = Path('/dev/shm/multispeaker_libricss_asr')
    for name, record in asr_receipt['files'].items():
        if digest(asr_root/name) != record['sha256']:
            raise ValueError('Original session0 ASR asset missing/corrupt: '+name)
    if verified:
        from .verified_source import recovered_datasets
        train,dev,audit=recovered_datasets(assets)
    else:
        train,dev,audit=datasets(assets)
    config = paper_config(a.size, True)
    sources = [__file__, 'baselines/spatialnet/streaming_data.py', 'baselines/spatialnet/training.py',
        'baselines/spatialnet/system.py', 'baselines/spatialnet/continuous.py',
        'baselines/spatialnet/validate_asr.py', 'evaluation/libricss_original_asr.py',
        'vendor/nbss/data_loaders/libricss.py', 'vendor/nbss/generate_rirs.py',
        'vendor/nbss/models/arch/SpatialNet.py', 'vendor/nbss/models/io/loss.py']
    protocol = dict(profile='full_original_source_corpus_disclosed_reconstruction', config=config,
        sources={str(Path(s).resolve()):digest(s) for s in sources},
        assets_sha256=digest(a.assets), parity_sha256=digest(out/'input_validation.json'),
        epochs=a.epochs, seed=a.seed, batch_size=2, mixtures_per_epoch=20000,
        updates_per_epoch=10000, optimizer='Adam', learning_rate=.001, decay=.99, clip_norm=5.,
        validation='All 544 original LibriCSS session0 utterances and original BLSTM/Kaldi; corrected dev minimum grid',
        asr_device=a.asr_device, checkpoint_every=a.checkpoint_every,
        reconstruction_choices=assets['reconstruction_choices'], original_paper_reproduction=False,
        gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
        gpurir_commit=subprocess.check_output(['git','-C','vendor/gpuRIR','rev-parse','HEAD'], text=True).strip())
    if verified:
        module='baselines/spatialnet/verified_source.py'
        protocol['sources'][str(Path(module).resolve())]=digest(module)
    if a.continue_from:
        previous_recipe=json.loads((a.continue_from/'protocol.json').read_text())
        for key in ['config','epochs','seed','batch_size','mixtures_per_epoch','updates_per_epoch','optimizer','learning_rate','decay','clip_norm','validation','asr_device','checkpoint_every','gpu','torch_version','gpurir_commit']:
            if protocol[key]!=previous_recipe[key]:
                raise ValueError('Changed training condition on continuation: '+key)
        for path,expected in previous_recipe['sources'].items():
            if Path(path).resolve()!=Path(__file__).resolve() and digest(path)!=expected:
                raise ValueError('Changed parent scientific implementation: '+path)
        protocol['restored_from']=dict(checkpoint=digest(a.continue_from/'latest.pt'),
            parent_protocol=digest(a.continue_from/'protocol.json'),path=str(a.continue_from))
    if a.resume:
        original=json.loads((out/'protocol.json').read_text())
        resume_protocol=dict(protocol,sources=dict(protocol['sources']))
        this_file=str(Path(__file__).resolve())
        previous='a79f66d3710ef0c0594fc547a506ddeb8ca2b1561596ca305e36ccb91246daba'
        prior_epoch_trainer='0bdc82e60aa204319f1e65d0f8c54f96b87513669d77c20c998ebbdedcf7f37b'
        previous_source=original['sources'].get(this_file)
        if previous_source in (previous,prior_epoch_trainer):
            resume_protocol['sources'][this_file]=previous_source
        if original!=resume_protocol or json.loads((out/'asset_audit.json').read_text())!=audit:
            raise ValueError('Resume protocol/assets changed')
        if original['sources'][this_file]!=protocol['sources'][this_file]:
            changes=['Optional stop after the native epoch validation, scheduler step and checkpoint.']
            if previous_source==previous:
                changes += ['Release unused PyTorch CUDA blocks before native gpuRIR generation.',
                            'Save first sixteen completed updates and use an exclusive writer lock.']
            json_save(out/'runtime_epoch_boundary.json', dict(original=previous_source,current=protocol['sources'][this_file],
                original_protocol_sha256=digest(out/'protocol.json'),
                changes=changes,
                numerics='The source sampler, GPU impulse response algorithm, model, optimizer and schedules are unchanged.'))
    else:
        json_save(out/'protocol.json', protocol); json_save(out/'asset_audit.json', audit)
    model = SpatialSystem(config).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.99)
    epoch = 1; next_batch = 0; updates = 0; loss_sum = 0.; best_epoch = None; best_metric = float('inf')
    resume_file=out/'latest.pt'
    if a.resume or a.continue_from:
        if not resume_file.is_file() and a.continue_from:
            resume_file=a.continue_from/'latest.pt'
        saved=torch.load(resume_file,map_location='cpu',weights_only=True)
        if saved['protocol_sha256']!=digest(resume_file.parent/'protocol.json'):
            raise ValueError('Saved optimizer state does not match originating protocol')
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
    def milestone():
        checkpoint()
        target=out/f'milestone_{a.stop_after_update}.pt'
        if not target.exists():
            tmp=target.with_suffix('.tmp')
            shutil.copyfile(out/'latest.pt',tmp)
            tmp.replace(target)
        if digest(target)!=digest(out/'latest.pt'):
            raise ValueError('Conflicting fixed training checkpoint')
        status('stopped_with_checkpoint')
        json_save(out/f'milestone_{a.stop_after_update}.json',dict(updates=updates,requested=a.stop_after_update,
            checkpoint=str(target),checkpoint_sha256=digest(target),protocol_sha256=digest(out/'protocol.json'),full_training_completed=False))
    def status(stage, **extra):
        value = dict(status=stage, pid=os.getpid(), time_unix=time.time(), epoch=epoch,
            completed_updates=updates, next_batch=next_batch, planned_epochs=a.epochs,
            planned_updates=a.epochs*10000, best_epoch=best_epoch,
            full_training_completed=stage=='completed_training_budget_evaluation_pending',
            original_paper_reproduction=False, **extra)
        json_save(out/'status.json', value)
        print(json.dumps(value), flush=True)
    if a.stop_after_update and updates>=a.stop_after_update:
        milestone()
        return
    def finished_epoch_boundary():
        if a.stop_after_epoch is None or epoch <= a.stop_after_epoch:
            return False
        if updates != a.stop_after_epoch * 10000 or next_batch != 0:
            raise ValueError('Saved optimizer has passed the requested epoch boundary')
        epoch_record=out/f'epoch_{a.stop_after_epoch:03d}.json'
        validation=out/f'validation_{a.stop_after_epoch:03d}.json'
        record=json.loads(epoch_record.read_text())
        weights=out/f'epoch_{a.stop_after_epoch:03d}.pt'
        if record['updates'] != updates or record['checkpoint_sha256'] != digest(weights):
            raise ValueError('Epoch record and saved weights disagree')
        status('stopped_after_validated_epoch',validated_epoch=a.stop_after_epoch)
        json_save(out/f'stop_epoch_{a.stop_after_epoch:03d}.json',dict(
            epoch=a.stop_after_epoch,updates=updates,checkpoint_sha256=digest(weights),
            validation_sha256=digest(validation),epoch_record_sha256=digest(epoch_record),
            resume_checkpoint_sha256=digest(out/'latest.pt'),protocol_sha256=digest(out/'protocol.json')))
        return True
    if finished_epoch_boundary():
        return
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
        if not a.resume or not (out/'latest.pt').exists(): checkpoint()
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
                # gpuRIR is a separate allocator. Let it use blocks that the completed
                # PyTorch update has already released, before the next physical scene.
                torch.cuda.empty_cache()
                x, y, metadata = default_collate_func([train[item] for item in batches[b]])
                row = train_batch(model, optimizer, x, y[:,:,config['reference']], 'cuda')
                loss_sum += row['loss']; next_batch = b+1; updates += 1
                if updates <= 16 or updates % a.checkpoint_every == 0: checkpoint()
                if a.stop_after_update and updates>=a.stop_after_update:
                    milestone()
                    return
                if updates == 1 or updates % 20 == 0:
                    live = dict(update=updates, epoch=epoch, batch=next_batch, attempt_started_unix=started,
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
            if finished_epoch_boundary():
                return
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
