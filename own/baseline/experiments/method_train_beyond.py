"""Matched twelve-epoch TA hybrid fine-tunes from the same local alpha-one initialization."""
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
import json
import random
import shutil
import tempfile
import time

import torch

from baselines.beyond_der.data import chunk_shuffle
from baselines.beyond_der.losses import components, hungarian_match, objective
from baselines.beyond_der.physical_batch import forward_recordings
from baselines.beyond_der.run import load_checkpoint, average
from baselines.beyond_der.train import validate_splits, record_loss
from baselines.beyond_der.train_cached import cache_examples, validate_cached, atomic_save
from evaluation.io import digest, read_jsonl
from experiments.qualify_beyond_activity import MANIFEST
from experiments.method_audit_beyond import OUT
from scripts.serial_experiments import save

CONFIG = Path('baselines/beyond_der/train_alpha2_config.json')
INIT = Path('checkpoints/beyond_der_local_hybrid_alpha1/averaged.pt')
SCRATCH = Path('/dev/shm/multispeaker_method_audit')
EPOCHS = 12


def physical_loss(out, y, cfg):
    a, z = out['activity_logits'][0], out['existence_logits'][0]
    slots = hungarian_match(a, y, list(range(y.shape[1])))
    part = components(a, z, y, slots, alpha=cfg['alpha'], reduction=cfg['reduction'])
    return objective(part, cfg['objective'], existence_weight=.1, gated_weight=.5)


def run(mode, train, dev, train_cache, dev_cache, cfg, protocol):
    dest = OUT / ('real_' + mode)
    dest.mkdir(exist_ok=True)
    if (dest/'averaged.pt').exists():
        return
    torch.manual_seed(2026)
    random.seed(2026)
    model, front, init = load_checkpoint(INIT, 'cuda')
    assert init['training_settings']['alpha'] == 1
    del init
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    gen = torch.Generator().manual_seed(2026)
    history = []
    with tempfile.TemporaryDirectory(dir=SCRATCH, prefix=mode+'_') as tmp:
        index = []
        for epoch in range(1, EPOCHS + 1):
            model.train()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            count = 0
            losses = 0.
            order = torch.randperm(len(train), generator=gen).tolist()
            for i in range(0, len(order), cfg['batch_size']):
                batch = order[i:i+cfg['batch_size']]
                opt.zero_grad(set_to_none=True)
                xs, ys = [], []
                for j in batch:
                    x, y, *_ = train_cache[j]
                    x, y = chunk_shuffle(x, y, gen, cfg['chunk_frames'], cfg['shuffle_probability'])
                    crop = round(cfg['crop_seconds'] * 1000 / front.frame_shift)
                    if len(x) > crop:
                        k = int(torch.randint(len(x)-crop+1, (), generator=gen))
                        x, y = x[k:k+crop], y[k:k+crop]
                    xs.append(x.cuda())
                    ys.append(y[:, y.any(0)].cuda())
                if mode == 'serial':
                    for x, y in zip(xs, ys, strict=True):
                        l = record_loss(model, x, y, cfg, gen)
                        (l / len(batch)).backward()
                        losses += l.item()
                else:
                    outs = forward_recordings(model, xs, gen)
                    l = torch.stack([physical_loss(o, y, cfg) for o,y in zip(outs,ys,strict=True)]).mean()
                    l.backward()
                    losses += l.item()*len(batch)
                    del outs
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip_norm'], error_if_nonfinite=True)
                opt.step()
                count += 1
            der, rows = validate_cached(model, dev, dev_cache, front, 'cuda', 2026)
            row = dict(epoch=epoch, steps=count*epoch, dev_der=der, loss=losses/len(train),
                       seconds=time.perf_counter()-start, gpu_peak_bytes=torch.cuda.max_memory_allocated())
            history.append(row)
            save(dest/'history.json', history)
            save(dest/f'dev_{epoch:02}.json',rows)
            print(mode,row,flush=True)
            path = Path(tmp)/f'epoch_{epoch:02}.pt'
            atomic_save(dict(format='beyond_der_reimplementation_v1', profile='local_method_audit',
                state_dict=model.state_dict(), model_config=model.configuration(), feature_config=asdict(front),
                training_settings=dict(cfg, epochs=EPOCHS), training_provenance=dict(protocol=protocol, batch=mode),
                training_steps=count*epoch, epoch=epoch, validation_der=der), path)
            index.append(dict(path=str(path),der=der,split='dev',count_mode='estimated'))
        save(dest/'dev_index.json', index)
        intermediate = dest/'averaged.writing'
        average(Namespace(index=dest/'dev_index.json',output=intermediate))
        intermediate.replace(dest/'averaged.pt')


def main():
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    sessions = [s for s in read_jsonl(MANIFEST) if s['dataset'] in ('mcorec','notsofar')]
    train = [s for s in sessions if s['split']=='train']
    dev = [s for s in sessions if s['split']=='dev']
    validate_splits(train,dev)
    cfg = json.loads(CONFIG.read_text())['training']
    assert len(train)==128 and cfg['pit_domain']=='first_reference_count'
    protocol = dict(train=[s['leakage_group'] for s in train],dev=[s['leakage_group'] for s in dev],
        init=digest(INIT),config=digest(CONFIG),manifest=digest(MANIFEST),implementation=digest(__file__),
        physical_forward=digest('baselines/beyond_der/physical_batch.py'),epochs=EPOCHS,seed=2026,
        selection='10 best full-Dev DER at .5 averaged separately in each arm; native .5/.5 fixed in both tests',
        evaluation='all historically exposed NOTSOFAR test and LOCATA eval task1/2 benchmark2, zero collar with overlap',
        torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),author_pretraining=False)
    p = OUT/'real_protocol.json'
    if p.exists() and json.loads(p.read_text()) != protocol:
        raise ValueError('Changed frozen protocol')
    save(p,protocol)
    if min(shutil.disk_usage(SCRATCH).free,shutil.disk_usage(OUT).free)<1_000_000_000:
        raise RuntimeError('Insufficient headroom for both retained averages')
    _, front, _ = load_checkpoint(INIT,'cpu')
    tc, te = cache_examples(train,front)
    dc, de = cache_examples(dev,front)
    prior=json.loads(Path('checkpoints/beyond_der_local_hybrid_alpha2/feature_evidence.json').read_text())
    assert [(r['feature_sha256'],r['labels_sha256']) for r in te+de]==[(r['feature_sha256'],r['labels_sha256']) for r in prior]
    for mode in ['physical','serial']:
        run(mode,train,dev,tc,dc,cfg,digest(p))

if __name__=='__main__':
    main()
