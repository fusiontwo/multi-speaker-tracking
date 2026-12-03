"""Fixed 12-step-per-arm replication of the registered CPU diagnostic."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent / 'spatex-paired-followup'
sys.path.insert(0, str(PRIOR))
import run as audit
import torch


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(name, value):
    path = OUT / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main():
    start = time.monotonic()
    prior = {p.name: checksum(p) for p in sorted(PRIOR.iterdir()) if p.is_file()}
    write('prior_hashes.json', prior)
    cg = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
    assert int((cg / 'memory.max').read_text()) <= 5 * 2**30
    assert os.sched_getaffinity(0) == {0, 1, 2} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    manifest = json.loads((PRIOR / 'scenes.json').read_text())
    meta = manifest['meta']
    config = audit.RUN / 'run/config.json'
    checkpoint = audit.RUN / 'gates/gate3_hold2_state.pt'
    assert checksum(config) == meta['config_sha256'] and checksum(checkpoint) == meta['checkpoint_sha256']
    assert prior['PREREG.md'] == meta['registration_sha256'] and prior['run.py'] == meta['script_sha256']
    assert audit.subprocess.check_output(['git', '-C', audit.TREE, 'rev-parse', 'HEAD'], text=True).strip() == meta['official_revision']
    assert str(torch.__version__) == meta['torch'] and audit.pra.constants.get('num_threads') == 2
    cfg = json.loads(config.read_text())
    loaded = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    assert loaded['passes'] == 237
    weights = loaded['model_state_dict']
    del loaded
    scenes, labels = audit.prepare(cfg)
    assert all(labels[k] == manifest[k] for k in labels)
    write('scenes.json', dict(meta=meta, **labels))
    print('Matched all eight scene hashes, crops, labels and disjoint speaker pools.', flush=True)

    def fresh():
        model = audit.network.Net(**cfg['model_params']).cpu()
        model.load_state_dict(weights, strict=True)
        return model

    baseline = fresh()
    controls = []
    old = json.loads((PRIOR/'gradients.json').read_text())['known']
    for index, scene in enumerate(scenes['known']):
        current = audit.gradient_control(baseline, scene)
        assert current['cue_gt'] == old[index]['cue_gt']
        assert current['gradient_cosines'] == old[index]['gradient_cosines']
        controls.append(current)
        write('gradients.json', dict(meta=meta, known=controls))
        print(f'Reproduced gradient control {index+1}/4.', flush=True)
    report = dict(meta=meta, runner_sha256=checksum(Path(__file__)), steps_per_arm=12, complete=False,
                  elapsed_seconds=0, train_log={k: [] for k in audit.ARMS}, evaluation={})

    def save():
        report.update(elapsed_seconds=time.monotonic()-start, cuda_initialized=torch.cuda.is_initialized(),
                      worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write('result.json', report)

    report['evaluation']['initial'] = audit.evaluate(baseline, scenes)
    del baseline
    save()
    print('Shared starting evaluation complete.', flush=True)
    # Process arms sequentially to release model and optimizer storage. Each registered
    # microbatch pair is reseeded before the forward passes, independently of arm order.
    for arm in audit.ARMS:
        model = fresh()
        opt = audit.network.optimizer(model, **cfg['optim'])
        scaler = torch.amp.GradScaler('cpu', enabled=False)
        for j in range(12):
            targets = [0, 0] if arm == 'standard' else ([1, 0] if j//4 % 2 else [0, 1])
            views = scenes['known'][j % 4][0]
            torch.manual_seed(8000+j)
            t = time.monotonic()
            res = audit.train_epoch_accumulated(model, audit.DEVICE, opt, [views[c] for c in targets], None,
                None, scaler=scaler, accumulation_steps=2, use_amp=False, is_main_process=False,
                grad_clip_norm=cfg['grad_clip_norm'], fail_on_nonfinite=cfg['fail_on_nonfinite'],
                skip_nonfinite_gradients=cfg['skip_nonfinite_gradients'],
                max_nonfinite_gradient_skips_per_epoch=cfg['max_nonfinite_gradient_skips_per_epoch'])
            assert {int(s['step']) for s in opt.state.values()} == {j+1}
            report['train_log'][arm].append(dict(step=j+1, adam_step=j+1, scene=j%4, targets=targets,
                seed=8000+j, loss=res['loss'], seconds=time.monotonic()-t))
            save()
            if (j+1) % 4 == 0:
                print(f'{arm} {j+1}/12 committed updates.', flush=True)
        report['evaluation'][arm] = audit.evaluate(model, scenes)
        save()
        print(f'{arm} endpoint captured.', flush=True)
        del model, opt, scaler
    report['contrasts'] = audit.compare(report['evaluation'])
    assert all(checksum(PRIOR/name) == value for name, value in prior.items())
    assert not torch.cuda.is_initialized()
    report['complete'] = True
    save()


if __name__ == '__main__':
    main()
