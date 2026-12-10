"""Hold-2 and release checkpoint audit. From baseline/, use
.artifacts/env/spatex-train-gpu/bin/python -I -B tools/spatex_fixed4_compat/direction_controls.py
Add --hold2 /path/to/snapshot if the live checkpoint has advanced.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', PRA_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='1', TORIO_USE_FFMPEG_VERSION='5')
ROOT = Path(__file__).resolve().parents[2]
TREE = ROOT / '.artifacts/src/spatex'
RUN = ROOT / '.artifacts/outputs/spatex-fixed4-retrain-20261202'
OUT = ROOT / 'evidence/inputs/spatex-fixed4-direction-controls.json'
sys.path.insert(0, str(TREE))
import pyroomacoustics
import torch
import torchaudio
from src.helpers.utils import scale_invariant_signal_noise_ratio as si_snr
from src.training.dataset import LibriSpeechTSEDataset, array_agnostic_collate_fn
from src.training.network_TACDeFTAN2 import Net

HOLD2_SHA = 'e43114d738e7a11576c54cb3dc5dcc743b0e2ee44e8d5d96c779f5f6b52c790d'
N = 16
ARMS = ('target', 'int1', 'int2', 'zero', 'shuffle')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_model(path, expected_sha, params):
    data = path.read_bytes()  # Digest and deserialize the very same bytes.
    if sha(data) != expected_sha:
        raise ValueError(f'{path} differs from the requested checkpoint ({expected_sha})')
    state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    model = Net(**params).cpu().eval()
    model.load_state_dict(state['model_state_dict'], strict=True)
    return model, state.get('passes')


def make_scenes(ds):
    scenes = []
    for i in range(N):
        item = ds[i]
        b = array_agnostic_collate_fn([item])
        refs = b['source_components'][0]
        assert torch.equal(refs[0], b['target'][0])
        torch.testing.assert_close(refs.sum(0), b['mixture'][0], atol=1e-6, rtol=1e-6)
        valid = b['mic_mask'][0].bool()
        assert valid.tolist() == [True] * 4 + [False] * 4
        md = item['metadata']
        angles = md['source_azimuths_deg']
        cues = [ds._get_azim_vector(a)[None] for a in angles]
        assert torch.equal(cues[0], b['azim_vec'])
        mix = b['mixture'][:, valid]
        info = dict(index=i, seed=md['sample_seed'], azimuths_deg=angles,
                    mixture_sha256=sha(mix.numpy().tobytes()), shuffle_donor=(i + 1) % N)
        scenes.append((mix, refs[:, valid], b['mic_mask'][:, valid], b['mic_xyz'][:, valid],
                       b['enrollment'], cues, info))
    return scenes


def scores(wave, refs):
    # Vectorize over the three references. Score mic 0 as in Gate 3.
    return si_snr(wave[:, :1].double().expand(len(refs), -1, -1), refs[:, :1].double()).tolist()


@torch.inference_mode()
def evaluate(model, scene, donor):
    mix, refs, mask, xyz, _, cues, _ = scene
    assert not torch.equal(cues[0], donor)
    baseline = scores(mix, refs)
    rows = {}
    for j, (name, cue) in enumerate(zip(ARMS, [*cues, torch.zeros_like(cues[0]), donor])):
        gt = j if j < len(refs) else 0
        wave, loss = model(mix, refs[gt:gt + 1], None, cue, mic_mask=mask, mic_xyz=xyz)
        s = scores(wave, refs)
        if j == 0:
            normal = wave
        rows[name] = dict(gt=gt, si_snr_db=s, si_snri_gt_db=s[gt] - baseline[gt],
                          loss=loss.item(), relative_wave_change=((wave - normal).norm() / normal.norm()).item())
    return dict(mix_si_snr_db=baseline, arms=rows)


def audit_gradient(model, scene):
    mix, refs, mask, xyz, enrollment, cues, _ = scene
    cue = cues[0].detach().requires_grad_()
    _, loss = model(mix, refs[:1], enrollment, cue, mic_mask=mask, mic_xyz=xyz)
    params = dict(model.named_parameters())
    leaves = {k: p for k, p in params.items() if k.startswith(('azim_embedding.', 'geom_embedding.'))}
    cue_grad, *grads = torch.autograd.grad(loss, (cue, *leaves.values()))
    by_layer = {}
    for key, grad in zip(leaves, grads):
        layer = '.'.join(key.split('.')[:2]) if key.startswith('azim_embedding.') else 'geom_embedding'
        by_layer.setdefault(layer, []).append(grad.double().norm())
    return dict(index=0, gt=0, loss=loss.item(), cue_grad_l2=cue_grad.norm().item(),
                cue_grad_nonzero=cue_grad.count_nonzero().item(), cue_dim=cue.numel(),
                parameter_grad_l2={k: torch.stack(v).norm().item() for k, v in by_layer.items()})


def summarize(rows):
    arms = [r['arms'] for r in rows]
    result = {}
    for name in ARMS:
        a = [r[name] for r in arms]
        gt = a[0]['gt']
        result[name] = dict(mean_si_snri_gt_db=mean(x['si_snri_gt_db'] for x in a),
                            mean_si_snr_db=[mean(x['si_snr_db'][i] for x in a) for i in range(3)],
                            gt_best_of_three=sum(all(x['si_snr_db'][gt] > x['si_snr_db'][i]
                                                     for i in range(3) if i != gt) for x in a),
                            mean_loss=mean(x['loss'] for x in a),
                            mean_relative_wave_change=mean(x['relative_wave_change'] for x in a))
    for k in (1, 2):
        matched = [r['target']['si_snr_db'] for r in arms]
        switched = [r[ARMS[k]]['si_snr_db'] for r in arms]
        result[ARMS[k]].update(
            switch_beats_original=sum(b[k] > b[0] for b in switched),
            both_directions_correct=sum(a[0] > a[k] and b[k] > b[0] for a, b in zip(matched, switched)),
            paired_effect_db=mean((b[k] - a[k]) + (a[0] - b[0]) for a, b in zip(matched, switched)))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--hold2', type=Path, default=RUN / 'gates/gate3_state.pt')
    args = ap.parse_args()
    cfg_path = RUN / 'run/config.json'
    cfg = json.loads(cfg_path.read_bytes())
    release = json.loads((TREE / 'checkpoints/manifest.json').read_text())[0]
    models = {}
    models['hold2'], passes = load_model(args.hold2, HOLD2_SHA, cfg['model_params'])
    models['85.pt'], _ = load_model(TREE / release['checkpoint'], release['sha256'], cfg['model_params'])
    hold = json.loads((RUN / 'gates/gate3_hold2.json').read_text())
    assert passes == hold['passes'] == 237 and N == hold['n_scenes'] and release['epoch'] == 85
    assert cfg['model_params']['cue_mode'] == 'doa_only'
    out = dict(
        device='cpu', precision='float32', torch=torch.__version__, torchaudio=torchaudio.__version__,
        pyroomacoustics=pyroomacoustics.__version__, scene_threads=2, model_threads=6,
        official_revision=subprocess.check_output(['git', '-C', TREE, 'rev-parse', 'HEAD'], text=True).strip(),
        config_sha256=sha(cfg_path.read_bytes()), script_sha256=sha(Path(__file__).read_bytes()),
        hold2=dict(sha256=HOLD2_SHA, passes=passes, historical_optimizer_steps=hold['optimizer_steps']),
        release=release, scene_count_per_set=N,
        design='Epoch 0, indices 0..15, same scenes across all arms and checkpoints. Four active microphones, '
               'full 16000 samples. Ground truth is the requested reverberant component for target/int1/int2 '
               'and component 0 for zero/shuffle. The shuffle cue is the next scene target cue, wrapping at 16. '
               'Enrollment is omitted uniformly in the DOA-only comparison. Official Net uses GT after waveform '
               'prediction for its loss. SI-SNR uses the official function on mic 0 in float64, source order '
               '[target,int1,int2]. Improvement subtracts the same-source mixture score. Wave change is relative '
               'L2 over all active channels versus the target-cued output. Gradient uses the official total loss '
               'on matched train item 0 with its real enrollment, in eval mode, with no optimizer.',
        gradient={}, sets={})
    torch.set_num_threads(2)
    specs = [('matched', 'train_data', 230), ('unseen', 'test_data', 20261203)]
    datasets = [LibriSpeechTSEDataset(**cfg[key], random_seed=seed, return_source_components=True)
                for _, key, seed in specs]
    overlap = set(datasets[0].speaker_ids) & set(datasets[1].speaker_ids)
    assert not overlap
    out['speaker_pool_overlap_count'] = len(overlap)
    seen_hashes = set()
    for (split, key, seed), ds in zip(specs, datasets):
        torch.set_num_threads(2)
        ds.set_epoch(0)
        scenes = make_scenes(ds)
        hashes = {s[-1]['mixture_sha256'] for s in scenes}
        assert len(hashes) == N and not hashes & seen_hashes
        seen_hashes.update(hashes)
        torch.set_num_threads(out['model_threads'])
        group = dict(subsets=cfg[key]['subsets'], base_seed=seed, scenes=[s[-1] for s in scenes], results={})
        out['sets'][split] = group
        for label, model in models.items():
            if split == 'matched':
                out['gradient'][label] = audit_gradient(model, scenes[0])
            rows = []
            for i, scene in enumerate(scenes):
                donor = scenes[scene[-1]['shuffle_donor']][5][0]
                rows.append(evaluate(model, scene, donor))
                print(f'{split} {label} {i + 1}/{N}', flush=True)
            group['results'][label] = dict(summary=summarize(rows), rows=rows)
    assert not torch.cuda.is_initialized()
    OUT.write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
