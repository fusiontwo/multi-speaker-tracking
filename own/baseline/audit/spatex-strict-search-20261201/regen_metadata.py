"""Metadata-only regeneration of SPATEX test scenes (no audio written, no room simulation).

Runs the UNMODIFIED official LibriSpeechTSEDataset.__getitem__ and _sample_array
(src/spatex @ 9d0cd2d5; blob-identical in all 7 public commits) and records every
random draw of each scene. Three substitutions, none of which consumes or reorders a
random draw (proved afterwards by field-for-field equality with scenes written by the
unmodified builder, compare_metadata.py):
  1. dataset._load_wav     -> same crop rule (randint(0, len - target) on the resampled
                              length, official torchaudio.load + Resample once per file,
                              length cached); returns zeros instead of audio.
  2. dataset._generate_room_rirs -> records (room_dim, rt60, source_distance) passed in
                              by _spatialize_reverb and returns 1-tap zero RIRs (the
                              official function draws nothing when room_dim is given).
  3. ds._rng_for_index     -> same seed composition and torch.Generator seeding, but the
                              Python Random is a subclass whose only override is uniform()
                              (logs a, b, value; random()/getrandbits untouched, so
                              _randbelow, choice, sample, randint are unchanged).
Seed rules: 'released' = dataset._compose_sample_seed (README default);
            'recovered' = random_seed + index (Phase-1 recovered rule, epoch 0 only).
Usage: regen_metadata.py SRC LIBRI OUT RULE SEG SUBSET[,SUBSET] INDEX_SPEC
INDEX_SPEC = 'all' or 'a-b' (inclusive).
"""
import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path

src, libri, out, rule, seg, subsets, index_spec = sys.argv[1:8]
sys.path.insert(0, src)
import torch
import torchaudio
torch.set_num_threads(int(os.environ.get('SPATEX_META_THREADS', '2')))
from src.training import build_testsets as builder, dataset

PINNED = {'dataset.py': '624e744ded3792475a0094eb41d9ba554ddfcc2a554e237feb6a586f218c1d01',
          'build_testsets.py': '717d54c7cfc10756ccf4508eb339113a354f59a845e70ff6a485d0ec97ae5855'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


assert sha(dataset.__file__) == PINNED['dataset.py'], 'official dataset.py changed'
assert sha(builder.__file__) == PINNED['build_testsets.py'], 'official build_testsets.py changed'
builder.COMMON['input_dir'] = libri

LENGTH = {}
LOG = {}
CALLS = {'load': 0, 'rir': 0, 'rng': 0}


def resampled_length(path, sr):
    if (path, sr) not in LENGTH:
        wav, orig_sr = torchaudio.load(path)
        wav = wav.mean(dim=0)
        if orig_sr != sr:
            wav = torchaudio.transforms.Resample(orig_sr, sr)(wav.unsqueeze(0)).squeeze(0)
        LENGTH[(path, sr)] = int(wav.shape[0])
    return LENGTH[(path, sr)]


def load_wav_meta(path, sr, target_samples, rng=None):
    CALLS['load'] += 1
    n = resampled_length(path, sr)
    start = 0
    if n > target_samples:
        max_start = n - target_samples
        start = (rng or random).randint(0, max_start) if max_start > 0 else 0
    LOG['loads'].append(dict(utt=os.path.basename(path), resampled_len=n, start=int(start),
                             padded=n < target_samples))
    return torch.zeros(target_samples)


def rir_meta(azimuths_deg, n_mics=4, mic_spacing=0.04, sr=8000, room_dim=None, rt60=0.4,
             source_distance=2.0, mic_height=1.5, rng=None, mic_xyz=None, return_direct=False):
    CALLS['rir'] += 1
    assert room_dim is not None and not return_direct
    LOG['room'] = dict(room_dim=[float(v) for v in room_dim], rt60_passed=float(rt60),
                       source_distance=float(source_distance))
    import numpy as np
    return [np.zeros((n_mics, 1), dtype=np.float32) for _ in azimuths_deg]


class LoggingRandom(random.Random):
    def uniform(self, a, b):
        value = super().uniform(a, b)
        LOG['uniform'].append([a, b, value])
        return value


# Random.__init_subclass__ re-binds _randbelow only if a subclass defines random() or
# getrandbits(); LoggingRandom defines neither, so every integer draw is unchanged.
assert 'random' not in LoggingRandom.__dict__ and 'getrandbits' not in LoggingRandom.__dict__


def recovered(base_seed, epoch, index):
    assert int(epoch) == 0
    return int(base_seed) + int(index)


def make_rng_for_index(ds):
    def _rng_for_index(idx):
        CALLS['rng'] += 1
        sample_epoch = ds.epoch if ds.dset == 'train' else 0
        sample_seed = dataset._compose_sample_seed(ds.random_seed, sample_epoch, int(idx))
        rng = LoggingRandom(sample_seed)
        torch_generator = torch.Generator()
        torch_generator.manual_seed(sample_seed)
        return rng, torch_generator, sample_seed
    return _rng_for_index


dataset._load_wav = load_wav_meta
dataset._generate_room_rirs = rir_meta
if rule == 'recovered':
    dataset._compose_sample_seed = recovered
else:
    assert rule == 'released'

seg_len = float(seg)
seg_tag = ('seg_%gs' % seg_len).replace('.0s', 's')
configs = builder._subset_configs()
summary = dict(rule=rule, segment=seg_tag, python=sys.version.split()[0], executable=sys.executable,
               torch=torch.__version__, torchaudio=torchaudio.__version__, platform=platform.platform(),
               torch_threads=torch.get_num_threads(), dataset_sha256=PINNED['dataset.py'],
               builder_sha256=PINNED['build_testsets.py'], script_sha256=sha(__file__), subsets={})
for subset in subsets.split(','):
    ds, cfg = builder._make_dataset(seg_len, 500, configs[subset])
    ds._rng_for_index = make_rng_for_index(ds)
    pool = ds._geometry_pool()
    if index_spec == 'all':
        indices = range(500)
    else:
        a, b = index_spec.split('-')
        indices = range(int(a), int(b) + 1)
    path = Path(out) / rule / seg_tag / (subset + '.jsonl')
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists(), 'refusing to overwrite ' + str(path)
    with open(path, 'w') as f:
        for idx in indices:
            LOG.clear()
            LOG.update(loads=[], uniform=[])
            item = ds[idx]
            meta = item['metadata']
            n = int(meta['n_valid_mics'])
            uni = LOG['uniform']
            n_az = len(uni) - 8  # array parameter, rt60, 3 room dims, distance, 2 SIR draws follow
            assert all(u[0] == 0 and u[1] == 360 for u in uni[:n_az]), uni
            array_param, rt60, rl, rw, rh, dist, sir1, sir2 = uni[n_az:]
            assert rt60[2] == meta['rt60'] and sir2[2] == meta['sir_db']
            assert [rl[2], rw[2], rh[2]] == LOG['room']['room_dim'] and dist[2] == LOG['room']['source_distance']
            loads = LOG['loads']
            row = dict(index=idx, sample_seed=int(meta['sample_seed']),
                       target_utt=loads[0]['utt'], enrollment_utt=loads[1]['utt'],
                       interferer_utts=[l['utt'] for l in loads[2:]],
                       crops=loads, azimuth_draws=len(uni[:n_az]),
                       source_azimuths_deg=meta['source_azimuths_deg'], azim_deg=meta['azim_deg'],
                       n_valid_mics=n, geometry_type=meta['geometry_type'],
                       array_param_range=array_param[:2], array_param=array_param[2],
                       mic_xyz=meta['mic_xyz'], rt60=meta['rt60'],
                       room_dim=LOG['room']['room_dim'], source_distance=LOG['room']['source_distance'],
                       sir_db_interferers=[sir1[2], sir2[2]], sir_db=meta['sir_db'])
            f.write(json.dumps(row, sort_keys=True) + '\n')
    summary['subsets'][subset] = dict(path=str(path), sha256=sha(path), count=len(indices),
                                      geometry_pool=pool)
summary['calls'] = CALLS
summary['distinct_files_loaded'] = len(LENGTH)
assert CALLS['load'] > 0 and CALLS['rir'] > 0 and CALLS['rng'] > 0
sp = Path(out) / rule / seg_tag / ('summary-' + subsets.replace(',', '+') + '.json')
assert not sp.exists()
sp.write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps({k: v for k, v in summary.items() if k != 'subsets'}),
      {k: v['sha256'][:12] for k, v in summary['subsets'].items()})
