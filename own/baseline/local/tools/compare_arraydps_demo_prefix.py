"""Compare newly sampled Table 2 estimates with the five observations for which the authors publish all draws."""
import hashlib
import json
from pathlib import Path
from statistics import fmean, pstdev
import sys

import numpy as np

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
sys.path.insert(0, str(base / 'recipes'))
from arraydps_spatial_score import audio, compare, digest


def read(path):
    return json.loads(path.read_bytes())


def distribution(seq):
    return dict(draws=seq, mean=fmean(seq), minimum=min(seq), maximum=max(seq), std=pstdev(seq))


def main():
    inputs = base / 'evidence/inputs'
    sources = [r for r in read(inputs / 'arraydps-spatial-controls.json')['demos'] if r['speakers'] == 2]
    local = root / 'outputs/arraydps-table2-independent'
    protocol = read(local / 'protocol.json')
    assert protocol['independent'] and protocol['table'] == 2
    summary = []
    for origin in sources:
        i = origin['merl_index']
        assert i == origin['author_index'] and origin['mix']['max_abs_pcm16'] == 0
        assert all(v['max_abs_pcm16'] == 0 for v in origin['reference_images'])
        author_path = inputs / ('arraydps-author-and-local-five.json' if i == 0 else f'arraydps-author-five-draws-{i:04d}.json')
        author = read(author_path)
        score_path = local.with_name(local.name + '-scores') / f'{i:04d}.json'
        record = read(score_path)
        manifest = root / 'data/arraydps/merl-2mix-test' / f'{i:04d}/manifest.json'
        assert digest(manifest) == record['input_manifest_sha256'] == author['mixture_manifest_sha256']
        assert record['id'] == author['merl_id'] == origin['merl_id']
        times, sample_seeds, channels = [], [], []
        for j, measured in enumerate(record['trials']):
            trial = local / f'{i:04d}/trial{j}/recordings.json'
            run = read(trial)
            assert digest(trial) == measured['trial_receipt_sha256']
            assert run['executable'] == protocol['executable'] and run['steps'] == 400
            assert run['channels'] == [1, 2, 3, 4] and run['mixture_sha256'] == read(manifest)['files']['mix']['sha256']
            assert run['seed'] == 1200400000 + 5*i + j
            times.append(run['inference_seconds'])
            sample_seeds.append(run['seed'])
            channels.append(measured['metrics'])
        assert len(times) == len(author['author_trials']) == 5
        metrics = {}
        for metric in ('SDR_dB', 'SI_SDR_dB', 'PESQ', 'eSTOI'):
            a = distribution([v['after_fcp']['metrics'][metric] for v in author['author_trials']])
            b = distribution([v[metric] for v in channels])
            metrics[metric] = dict(author_rendered=a, independent_raw=b, difference_of_means=b['mean']-a['mean'])
        summary.append(dict(merl_index=i, id=record['id'], author_trial_report_sha256=digest(author_path),
                            raw_score_sha256=digest(score_path), inputs_sha256=digest(manifest), metrics=metrics,
                            seeds=sample_seeds, inference_seconds=times, author_page_ml=author['published_ml_trial']))
    assert sorted(r['merl_index'] for r in summary) == list(range(5))
    result = dict(author_revision=author['author_revision'], independent_protocol_sha256=digest(local / 'protocol.json'),
                  observations=summary, draws_per_run=25, total_official_observations=3000,
                  scope='All five released four-channel WSJ0-2Mix demo observations. Author virtual-source WAVs '
                  'were rendered with released FCP. Their random seeds and full-precision tensors are unavailable.')
    control = root / 'outputs/arraydps-author-demo-0001-readme-independent'
    if (control / 'recordings.json').exists():
        run = read(control / 'recordings.json')
        dst = local / '0001/trial0/recordings.json'
        first = read(dst)
        assert run['release_readme'] and not first['release_readme']
        for k in ('seed', 'executable', 'steps', 'frames', 'mixture_sha256', 'channels', 'analysis_pcm_sha256'):
            assert run[k] == first[k]
        folder = root / 'data/arraydps/merl-2mix-test/0001'
        manifest = read(folder / 'manifest.json')
        reference = np.stack([audio(folder, manifest['files'][key]) for key in ('s1', 's2')])
        with np.load(control / 'reference_channel.npz', allow_pickle=False) as archive:
            estimates = archive['estimates']
        assert hashlib.sha256(estimates.tobytes()).hexdigest() == run['estimates_sha256']
        result['matched_seed_readme_control'] = dict(index=1, seed=run['seed'], input_sha256=run['mixture_sha256'],
                  canonical_receipt_sha256=digest(dst), readme_receipt_sha256=digest(control / 'recordings.json'),
                  paper=read(local.with_name(local.name + '-scores') / '0001.json')['trials'][0]['metrics'],
                  release_readme=compare(reference, estimates.astype(np.float64))['metrics'],
                  changed_settings={k:[first[k],run[k]] for k in ('guidance','sigma_min','sigma_max','rho','churn',
                                    'reference_snr_gate','iva_rescale','ref_guidance','hop_length') if first[k]!=run[k]})
    dest = inputs / 'arraydps-five-author-observations.json'
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print([(r['merl_index'], r['metrics']['SI_SDR_dB']['difference_of_means']) for r in summary])
    print(result.get('matched_seed_readme_control', {}))


if __name__ == '__main__':
    main()
