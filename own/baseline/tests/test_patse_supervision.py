import json
from pathlib import Path

import numpy as np
import pytest
import torch

from baselines.patse.components import activity_aware_loss
from baselines.patse.training_data import SupervisedDataset, read_example
from baselines.patse.supervised_inference import load_supervised
from baselines.patse.validate_supervised import fixture
from evaluation.io import digest


def write_manifest(folder):
    batch = fixture(64000)
    values = {k: v[0].numpy() for k, v in batch.items()}
    rows = []
    for split, gain in [('train', 1.), ('dev', .8)]:
        path = folder/(split+'.npz')
        np.savez(path, **dict(values, mixture=values['mixture']*gain, reference=values['reference']*gain))
        rows.append(dict(id=split, path=path.name, sha256=digest(path), split=split,
            session=split, speaker_ids=[split], source_utterance_ids=[split], room_id=split,
            target_id=split, geometry_provenance='analytic test fixture',
            reference_provenance='analytic test fixture', activity_provenance='exact analytic support'))
    path = folder/'manifest.json'
    path.write_text(json.dumps(dict(schema='patse_aligned_supervision_v1',
        purpose='synthetic_software_contract', examples=rows)))
    return path


def test_manifest_blocks_fixture_training_and_speaker_leakage(tmp_path):
    path = write_manifest(tmp_path)
    with pytest.raises(ValueError, match='fixtures'):
        SupervisedDataset(path, 'train', sample_rate=16000, samples=64000)
    data = SupervisedDataset(path, 'train', sample_rate=16000, samples=64000, allow_contract=True)
    assert data[0]['mixture'].shape == (4, 64000)
    spec = json.loads(path.read_text()); spec['examples'][1]['speaker_ids'].append('train')
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='leakage: speaker_ids'):
        SupervisedDataset(path, 'train', sample_rate=16000, samples=64000, allow_contract=True)


def test_missing_geometry_and_changed_files_are_rejected(tmp_path):
    path = write_manifest(tmp_path)
    example = tmp_path/'train.npz'
    with np.load(example) as data:
        values = {k: data[k] for k in data.files if k != 'microphones_m'}
    np.savez(example, **values)
    with pytest.raises(ValueError, match='hash mismatch'):
        SupervisedDataset(path, 'train', sample_rate=16000, samples=64000, allow_contract=True)
    with pytest.raises(ValueError, match='supervision fields'):
        read_example(example, 16000, 64000)


def test_reference_loss_uses_region_sum_and_non_scale_invariant_snr():
    target = torch.tensor([0., 0., 2., -1.])
    predicted = torch.tensor([.2, -.4, 1., -.5], requires_grad=True)
    silent = torch.tensor([True, True, False, False]); eps = 1e-8
    value = activity_aware_loss(predicted, target, silent, eps)
    expected = .005*10*np.log10(.2**2+.4**2+eps)-10*np.log10(5./(1.+.25+eps))
    assert float(value.detach()) == pytest.approx(expected, abs=1e-6)
    value.backward(); assert torch.isfinite(predicted.grad).all()


def test_contract_checkpoint_cannot_become_a_trained_baseline(tmp_path):
    path = tmp_path/'contract.pt'
    torch.save(dict(kind='patse_synthetic_supervised_contract'), path)
    with pytest.raises(ValueError, match='software fixtures'):
        load_supervised(path, 'cpu')


def test_exact_unused_parameter_set_matches_unchanged_tiger_forward():
    from baselines.patse.tiger_backbone import load_backbone
    from baselines.patse.training import upstream_disconnected_parameters
    backbone, _ = load_backbone('checkpoints/tiger', 'cpu')
    separator = backbone.separator.train()
    output = separator(torch.randn(1, separator.nband, 128, 17))
    output.square().mean().backward()
    actual = {name for name, p in separator.named_parameters() if p.grad is None}
    assert actual == upstream_disconnected_parameters(separator)
    assert len(actual) == 18
