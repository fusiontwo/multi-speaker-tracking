"""Run from any directory with the pinned SPATEX training interpreter and -IB."""
import os
import time

START = time.monotonic()
os.sched_setaffinity(0, {0, 1, 2})
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='3', MKL_NUM_THREADS='3',
                  OPENBLAS_NUM_THREADS='1', PRA_NUM_THREADS='2', TORIO_USE_FFMPEG_VERSION='5')

import hashlib
import io
import json
from pathlib import Path
import signal
from statistics import mean
import subprocess
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
TREE = ROOT / '.artifacts/src/spatex'
RUN = ROOT / '.artifacts/outputs/spatex-fixed4-retrain-20261202'
sys.path.insert(0, str(TREE))

import numpy as np
import pyroomacoustics as pra
import torch
from src.training import network_TACDeFTAN2 as network
from src.training.dataset import LibriSpeechTSEDataset, array_agnostic_collate_fn
from src.training.train import train_epoch_accumulated

DEVICE = torch.device('cpu')
CROP = 2048
ARMS = ('standard', 'paired')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(name, data):
    temp = OUT / (name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(OUT / name)


def elapsed():
    return time.monotonic() - START


def hard_stop(*_):
    raise TimeoutError('Wall-clock budget exhausted')


def prepare(cfg):
    datasets = {key: LibriSpeechTSEDataset(**cfg[field], random_seed=seed, return_source_components=True)
                for key, field, seed in [('known', 'train_data', 230), ('heldout', 'val_data', 42)]}
    overlap = set(datasets['known'].speaker_ids) & set(datasets['heldout'].speaker_ids)
    assert not overlap
    scenes, manifest = {}, {}
    hashes = set()
    for split, ds in datasets.items():
        scenes[split], manifest[split] = [], []
        ds.set_epoch(0)
        for index in range(4):
            item = ds[index]
            refs = item['source_components']
            mx = item['mixture']
            mask = item['mic_mask'].bool()
            assert mask.tolist() == [True] * 4 + [False] * 4
            residual = (refs[:, mask].sum(0) - mx[mask]).abs().max().item()
            assert torch.equal(refs[0], item['target']) and residual <= 1e-5
            angles = item['metadata']['source_azimuths_deg']
            cues = [ds._get_azim_vector(a) for a in angles]
            assert torch.equal(cues[0], item['azim_vec']) and len(cues) == 3
            assert all(not torch.equal(cues[i], cues[j]) for i in range(3) for j in range(i))
            powers = refs[:2, 0].double().unfold(-1, CROP, CROP).square().mean(-1)
            window = powers.min(dim=0).values.argmax().item()
            assert powers[:, window].min().item() > 1e-10
            lo = window * CROP
            mixture_hash = digest(mx.numpy().tobytes())
            assert mixture_hash not in hashes
            hashes.add(mixture_hash)
            batch = array_agnostic_collate_fn([item])
            batch = {k: v for k, v in batch.items() if k not in ('source_components', 'source_directions')}
            batch['mixture'] = batch['mixture'][..., lo:lo+CROP].contiguous()
            refs = refs[..., lo:lo+CROP].contiguous()
            views = [dict(batch, azim_vec=c[None], target=r[None]) for c, r in zip(cues, refs)]
            scenes[split].append((views, refs))
            manifest[split].append(dict(index=index, sample_seed=item['metadata']['sample_seed'],
                source_azimuths_deg=angles, crop_start=lo, crop_samples=CROP, reference_power=powers[:, window].tolist(),
                mixture_sha256=mixture_hash, crop_sha256=digest(batch['mixture'].numpy().tobytes()),
                max_component_sum_error=residual, target0_exact=True, original_cue_exact=True))
    return scenes, dict(scenes=manifest, speaker_pool_overlap=len(overlap),
                        speaker_pool_sizes={k: len(ds.speaker_ids) for k, ds in datasets.items()})


def predict(model, view, cue, target):
    return model(view['mixture'], target, view['enrollment'], cue, mic_mask=view['mic_mask'], mic_xyz=view['mic_xyz'])


def gradient_control(model, scene):
    views, refs = scene
    model.eval()
    params = dict(model.named_parameters())
    subset = [k for k in params if k.startswith('azim_embedding.')]
    assert subset
    rows, vectors, times = {}, {}, []
    for c in [0, 1]:
        wave = None
        for t in [0, 1]:
            start = time.monotonic()
            output, loss = predict(model, views[0], views[c]['azim_vec'], refs[t:t+1])
            if wave is None:
                wave = output.detach()
            diff = (output.detach() - wave).abs().max().item()
            assert diff == 0
            grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
            grad = {k: (torch.zeros_like(p) if g is None else g).reshape(-1)
                    for (k, p), g in zip(params.items(), grads)}
            tag = f'{c}{t}'
            vectors[tag] = {name: torch.cat([grad[k] for k in keys]).double()
                            for name, keys in [('all', params), ('azimuth', subset)]}
            norms = {k: v.norm().item() for k, v in vectors[tag].items()}
            assert all(np.isfinite(v) and v > 0 for v in norms.values())
            rows[tag] = dict(loss=loss.item(), grad_l2=norms, fixed_cue_wave_max_diff=diff)
            times.append(time.monotonic() - start)
    cosines = {}
    for a, b in [('00', '11'), ('00', '01'), ('11', '10'), ('00', '10'), ('11', '01')]:
        cosines[a + '_' + b] = {k: torch.nn.functional.cosine_similarity(v, vectors[b][k], dim=0).item()
                                  for k, v in vectors[a].items()}
    return dict(cue_gt=rows, gradient_cosines=cosines, forward_backward_seconds=times)


def scores(wave, refs):
    y, r = wave[0, 0].double(), refs[:, 0].double()
    projection = ((r * y).sum(1) / r.square().sum(1))[:, None] * r
    result = 10 * torch.log10(projection.square().sum(1) / (y - projection).square().sum(1))
    assert result.isfinite().all()
    return result.tolist()


@torch.inference_mode()
def evaluate(model, scenes):
    model.eval()
    results = {}
    for split, items in scenes.items():
        rows = []
        for i, (views, refs) in enumerate(items):
            mix = scores(views[0]['mixture'], refs)
            values = {}
            for name, cue in [(str(c), views[c]['azim_vec']) for c in range(3)] + [
                    ('zero', torch.zeros_like(views[0]['azim_vec']))]:
                wave = predict(model, views[0], cue, None)
                s = scores(wave, refs)
                values[name] = dict(si_snr=s, si_snri=[a-b for a, b in zip(s, mix)], pref1=s[1]-s[0])
            p, q = (values[str(c)]['pref1'] for c in (0, 1))
            rows.append(dict(index=i, mix_si_snr=mix, cues=values, interaction=q-p,
                             normal=p < 0, switched=q > 0, joint=p < 0 and q > 0))
        summary = {key: sum(r[key] for r in rows) for key in ['normal', 'switched', 'joint']}
        summary.update(interaction=mean(r['interaction'] for r in rows), zero_shared_interaction=0,
                       zero_shared_joint=0)
        for c in range(3):
            matched = [r['cues'][str(c)] for r in rows]
            summary[f'si_snri_{c}'] = mean(a['si_snri'][c] for a in matched)
            summary[f'best_of_three_{c}'] = sum(all(a['si_snr'][c] > a['si_snr'][j]
                                                    for j in range(3) if j != c) for a in matched)
        results[split] = dict(rows=rows, summary=summary)
    return results


def compare(evaluations):
    result = {}
    for split in ('known', 'heldout'):
        a, b = (evaluations[k][split]['summary'] for k in ARMS)
        delta = {k: b[k] - a[k] for k in ('interaction', 'joint', 'si_snri_0', 'si_snri_1')}
        criteria = dict(interaction=delta['interaction'] >= 3, joint=delta['joint'] >= 1,
                        normal=b['normal'] >= 3, gain1=delta['si_snri_1'] >= 1, retained0=delta['si_snri_0'] >= -3)
        result[split] = dict(paired_minus_standard=delta, criteria=criteria, supportive=all(criteria.values()))
    return result


def main():
    signal.signal(signal.SIGALRM, hard_stop)
    signal.setitimer(signal.ITIMER_REAL, max(1, 1160 - elapsed()))
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    assert os.sched_getaffinity(0) == {0, 1, 2} and not torch.cuda.is_initialized()
    checkpoint = (RUN / 'gates/gate3_hold2_state.pt').read_bytes()
    config = (RUN / 'run/config.json').read_bytes()
    assert digest(checkpoint) == 'e43114d738e7a11576c54cb3dc5dcc743b0e2ee44e8d5d96c779f5f6b52c790d'
    assert digest(config) == 'c9df7ee98d51fe5beb91f2719f3e6f1e9f050323b98a50d8979314f93b27d5d2'
    cfg = json.loads(config)
    rev = subprocess.check_output(['git', '-C', TREE, 'rev-parse', 'HEAD'], text=True).strip()
    assert rev.startswith('9d0cd2d5') and cfg['model_params']['cue_mode'] == 'doa_only'
    meta = dict(checkpoint_sha256=digest(checkpoint), config_sha256=digest(config), official_revision=rev,
                script_sha256=digest(Path(__file__).read_bytes()), registration_sha256=digest((OUT/'PREREG.md').read_bytes()),
                device='cpu', affinity=sorted(os.sched_getaffinity(0)), threads=torch.get_num_threads(),
                torch=str(torch.__version__), pra=pra.__version__, pra_threads=pra.constants.get('num_threads'))
    state = torch.load(io.BytesIO(checkpoint), map_location='cpu', weights_only=True)
    assert state['passes'] == 237 and meta['pra_threads'] == 2
    def fresh():
        model = network.Net(**cfg['model_params']).cpu()
        model.load_state_dict(state['model_state_dict'], strict=True)
        return model

    scenes, manifest = prepare(cfg)
    write('scenes.json', dict(meta=meta, **manifest))
    base = fresh()
    gradients = []
    for i, scene in enumerate(scenes['known']):
        gradients.append(gradient_control(base, scene))
        write('gradients.json', dict(meta=meta, known=gradients))
        print(f'gradient control {i+1}/4 elapsed={elapsed():.1f}s', flush=True)
    slow = max(max(g['forward_backward_seconds']) for g in gradients)
    projected = {n: elapsed() + 1.5*slow*(4*n) + slow*96 + 60 for n in (24, 12)}
    steps = next((n for n in (24, 12) if projected[n] <= 1140), 0)
    report = dict(meta=meta, slowest_fb_seconds=slow, projected_total_seconds=projected,
                  steps_per_arm=steps, train_log={k: [] for k in ARMS}, complete=False)
    write('result.json', report)
    if not steps:
        return
    models = {k: fresh() for k in ARMS}
    opts = {k: network.optimizer(m, **cfg['optim']) for k, m in models.items()}
    scalers = {k: torch.amp.GradScaler('cpu', enabled=False) for k in ARMS}
    try:
        report['evaluation'] = {'initial': evaluate(base, scenes)}
        for step in range(steps):
            scene = step % 4
            views = scenes['known'][scene][0]
            for arm in ARMS:
                targets = [0, 0] if arm == 'standard' else ([0, 1] if step//4 % 2 == 0 else [1, 0])
                torch.manual_seed(8000 + step)
                t = time.monotonic()
                opt = opts[arm]
                metrics = train_epoch_accumulated(models[arm], DEVICE, opt, [views[j] for j in targets], None,
                    None, scaler=scalers[arm], accumulation_steps=2, use_amp=False, is_main_process=False,
                    grad_clip_norm=cfg['grad_clip_norm'], fail_on_nonfinite=cfg['fail_on_nonfinite'],
                    skip_nonfinite_gradients=cfg['skip_nonfinite_gradients'],
                    max_nonfinite_gradient_skips_per_epoch=cfg['max_nonfinite_gradient_skips_per_epoch'])
                adam_step = max((int(s['step']) for s in opt.state.values()), default=0)
                report['train_log'][arm].append(dict(step=step+1, scene=scene, targets=targets, seed=8000+step,
                    loss=metrics['loss'], adam_step=adam_step, seconds=time.monotonic()-t))
                if adam_step != step+1:
                    raise RuntimeError('Adam skipped an update; endpoints are not comparable')
            write('result.json', report)
            if (step+1) % 4 == 0:
                print(f'matched updates {step+1}/{steps} elapsed={elapsed():.1f}s', flush=True)
        for k, model in models.items():
            report['evaluation'][k] = evaluate(model, scenes)
        report['contrasts'] = compare(report['evaluation'])
        report['complete'] = True
    finally:
        report['elapsed_seconds'] = elapsed()
        report['cuda_initialized'] = torch.cuda.is_initialized()
        write('result.json', report)
    print(json.dumps(report['contrasts']), flush=True)


if __name__ == '__main__':
    main()
