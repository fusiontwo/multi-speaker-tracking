"""Timing-addendum experiment. Pass the UNIX start time of the original CPU audit."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as audit
import json
import signal
import time

import torch


def main(origin):
    def elapsed():
        return time.time() - origin

    remaining = 1165 - elapsed()
    if remaining <= 0:
        raise TimeoutError('Combined time budget already exhausted')
    signal.signal(signal.SIGALRM, audit.hard_stop)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cfg_bytes = (audit.RUN / 'run/config.json').read_bytes()
    cfg = json.loads(cfg_bytes)
    known = json.loads((audit.OUT / 'scenes.json').read_text())
    meta = known['meta']
    assert audit.digest(cfg_bytes) == meta['config_sha256']
    assert audit.digest(Path(audit.__file__).read_bytes()) == meta['script_sha256']
    assert audit.os.sched_getaffinity(0) == {0, 1, 2} and not torch.cuda.is_initialized()
    checkpoint = (audit.RUN / 'gates/gate3_hold2_state.pt').read_bytes()
    assert audit.digest(checkpoint) == meta['checkpoint_sha256']
    state = torch.load(audit.io.BytesIO(checkpoint), map_location='cpu', weights_only=True)
    scenes, manifest = audit.prepare(cfg)
    assert all(manifest[key] == known[key] for key in manifest)

    def fresh():
        model = audit.network.Net(**cfg['model_params']).cpu()
        model.load_state_dict(state['model_state_dict'], strict=True)
        return model

    def train_step(model, opt, views, targets, step):
        torch.manual_seed(8000 + step)
        res = audit.train_epoch_accumulated(model, audit.DEVICE, opt, [views[c] for c in targets], None, None,
            scaler=torch.amp.GradScaler('cpu', enabled=False), accumulation_steps=2, use_amp=False,
            is_main_process=False, grad_clip_norm=cfg['grad_clip_norm'], fail_on_nonfinite=cfg['fail_on_nonfinite'],
            skip_nonfinite_gradients=cfg['skip_nonfinite_gradients'],
            max_nonfinite_gradient_skips_per_epoch=cfg['max_nonfinite_gradient_skips_per_epoch'])
        return res['loss']

    probe = fresh().eval()
    views = scenes['known'][0][0]
    inference, update = [], []
    with torch.inference_mode():
        for cue in [v['azim_vec'] for v in views] + [torch.zeros_like(views[0]['azim_vec'])]:
            t = time.monotonic()
            audit.predict(probe, views[0], cue, None)
            inference.append(time.monotonic() - t)
    optimizer = audit.network.optimizer(probe, **cfg['optim'])
    for i in range(2):
        t = time.monotonic()
        train_step(probe, optimizer, scenes['known'][i][0], [0, 0], i)
        update.append(time.monotonic() - t)
    del probe, optimizer
    assessed_at = elapsed()
    projection = assessed_at + 1.3 * (96 * max(inference) + 24 * max(update)) + 60
    steps = 12 if projection <= 1140 else 0
    report = dict(meta=meta, addendum_sha256=audit.digest((audit.OUT/'TIMING_ADDENDUM.md').read_bytes()),
                  mini_script_sha256=audit.digest(Path(__file__).read_bytes()), origin_unix=origin,
                  timing_assessed_at=assessed_at, inference_seconds=inference, update_seconds=update,
                  projected_total_seconds=projection, steps_per_arm=steps, complete=False,
                  train_log={k: [] for k in audit.ARMS}, evaluation={})
    print(f'calibrated projection {projection:.1f}s from original start; {steps} updates per arm', flush=True)
    try:
        if not steps:
            return
        models = {k: fresh() for k in audit.ARMS}
        opts = {k: audit.network.optimizer(m, **cfg['optim']) for k, m in models.items()}
        report['evaluation']['initial'] = audit.evaluate(fresh(), scenes)
        for j in range(steps):
            for arm in audit.ARMS:
                targets = [0, 0] if arm == 'standard' else ([1, 0] if j//4 % 2 else [0, 1])
                t = time.monotonic()
                loss = train_step(models[arm], opts[arm], scenes['known'][j % 4][0], targets, j)
                adam_steps = {int(s['step']) for s in opts[arm].state.values()}
                if adam_steps != {j + 1}:
                    raise RuntimeError(f'Unequal optimizer updates at step {j+1}: {adam_steps}')
                report['train_log'][arm].append(dict(step=j+1, adam_step=j+1, scene=j%4, targets=targets,
                    seed=8000+j, loss=loss, seconds=time.monotonic()-t))
            audit.write('mini_result.json', report)
            if (j+1) % 4 == 0:
                print(f'matched updates {j+1}/{steps}; combined elapsed {elapsed():.1f}s', flush=True)
        for k in audit.ARMS:
            report['evaluation'][k] = audit.evaluate(models[k], scenes)
        report['contrasts'] = audit.compare(report['evaluation'])
        report['complete'] = True
    finally:
        report['elapsed_seconds'] = elapsed()
        report['cuda_initialized'] = torch.cuda.is_initialized()
        audit.write('mini_result.json', report)


if __name__ == '__main__':
    main(float(sys.argv[1]))
