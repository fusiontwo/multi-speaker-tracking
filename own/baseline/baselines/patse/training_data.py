"""Strict supervised PATSE inputs; never infer geometry or clean targets.

Each NPZ is an already aligned example. The manifest must identify original
sources, split groups, target convention and metadata provenance. Missing
information is an error, not an invitation to synthesize labels.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from evaluation.io import digest


def read_example(path, sample_rate, samples):
    with np.load(path, allow_pickle=False) as source:
        required = {'mixture', 'reference', 'silent_mask', 'microphones_m',
                    'source_direction', 'sound_speed_m_s', 'sample_rate'}
        if not required.issubset(source.files):
            raise ValueError('Missing measured/simulated supervision fields: '+str(required-set(source.files)))
        values = {key: np.array(source[key], copy=True) for key in required}
    x, y, mask = values['mixture'], values['reference'], values['silent_mask']
    if int(values['sample_rate']) != sample_rate:
        raise ValueError('No implicit resampling of aligned supervision')
    if x.shape != (4, samples) or y.shape != (samples,) or mask.shape != y.shape:
        raise ValueError('Require aligned four-channel mixture, target and sample mask')
    if x.dtype != np.float32 or y.dtype != np.float32 or mask.dtype != np.bool_:
        raise ValueError('Require explicit float32 audio and boolean silence labels')
    if not mask.any() or mask.all():
        raise ValueError('Empty silent/active regions: original aggregation is unspecified')
    xyz, direction = values['microphones_m'], values['source_direction']
    if xyz.shape != (4, 3) or direction.shape != (3,):
        raise ValueError('Ordered microphone coordinates and one fixed target direction required')
    if len(np.unique(xyz, axis=0)) != 4 or not np.isclose(np.linalg.norm(direction), 1., atol=1e-5):
        raise ValueError('Distinct microphones and explicit unit direction required')
    if float(values['sound_speed_m_s']) <= 0 or not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError('Nonfinite supervision or invalid sound speed')
    if not np.sum(y[~mask].astype(np.float64)**2) > 0:
        raise ValueError('No target energy in annotated active region')
    return {k: torch.from_numpy(v) if v.ndim else torch.as_tensor(v)
            for k, v in values.items()}


class SupervisedDataset(Dataset):
    def __init__(self, manifest, split, *, sample_rate, samples, allow_contract=False):
        self.manifest = Path(manifest).resolve()
        self.spec = json.loads(self.manifest.read_text())
        if self.spec.get('schema') != 'patse_aligned_supervision_v1':
            raise ValueError('Explicit supervision schema required')
        if self.spec.get('purpose') == 'synthetic_software_contract' and not allow_contract:
            raise ValueError('Synthetic software fixtures are forbidden as research training inputs')
        if self.spec.get('purpose') not in ('research_training', 'synthetic_software_contract'):
            raise ValueError('Declare research_training or synthetic_software_contract')
        if split not in ('train', 'dev'):
            raise ValueError('Training cannot read test data')
        self.sample_rate, self.samples = sample_rate, samples
        rows = self.spec['examples']
        required = {'id', 'path', 'sha256', 'split', 'session', 'speaker_ids',
                    'source_utterance_ids', 'room_id', 'target_id',
                    'geometry_provenance', 'reference_provenance', 'activity_provenance'}
        seen = set()
        for row in rows:
            if not required.issubset(row) or any(not row[k] for k in required):
                raise ValueError('Incomplete supervision/split provenance')
            if row['id'] in seen or row['split'] not in ('train', 'dev'):
                raise ValueError('Duplicate example or test data in training manifest')
            seen.add(row['id'])
            if not isinstance(row['speaker_ids'], list) or not isinstance(row['source_utterance_ids'], list):
                raise ValueError('Source identities must be explicit lists')
            if row['target_id'] not in row['speaker_ids']:
                raise ValueError('Target speaker absent from source identities')
        for key in ('session', 'room_id', 'speaker_ids', 'source_utterance_ids', 'sha256'):
            groups = {}
            for name in ('train', 'dev'):
                groups[name] = {item for row in rows if row['split'] == name
                    for item in (row[key] if isinstance(row[key], list) else [row[key]])}
            if groups['train'] & groups['dev']:
                raise ValueError('Train/dev leakage: '+key)
        self.rows = [row for row in rows if row['split'] == split]
        if not self.rows:
            raise ValueError('Empty requested training/validation split')
        self.paths = []
        for row in self.rows:
            path = (self.manifest.parent / row['path']).resolve()
            if digest(path) != row['sha256']:
                raise ValueError('Supervision hash mismatch: '+str(path))
            read_example(path, sample_rate, samples)
            self.paths.append(path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return read_example(self.paths[index], self.sample_rate, self.samples)
