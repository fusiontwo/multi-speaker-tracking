"""Actual original-audio, original-simulator transport parity before full training."""
from baselines.spatialnet.streaming_data import datasets
from data_loaders.libricss import LibriCSSDataset
from baselines.spatialnet.system import SpatialSystem, paper_config
from baselines.spatialnet.training import train_batch
from evaluation.io import digest
import copy
import argparse
import io
import json
from pathlib import Path
import tempfile
import time
import fsspec
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch


class LocalFiles:
    def __init__(self, original, directory, suffix):
        self.original, self.directory, self.suffix = original, Path(directory), suffix
    def __len__(self):
        return len(self.original)
    def __getitem__(self, index):
        path = self.directory/f'{index}{self.suffix}'
        path.write_bytes(self.original[index].getvalue())
        return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', default='configs/spatialnet_streaming_original.json')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2026); np.random.seed(2026)
    torch.use_deterministic_algorithms(True)
    config_path = Path(args.assets)
    assets = json.loads(config_path.read_text())
    train, dev, audit = datasets(assets)
    assert train.__class__.__getitem__ is LibriCSSDataset.__getitem__
    assert train.__class__.__len__ is LibriCSSDataset.__len__
    start = time.perf_counter()
    # Verify one independently obtained original Parquet audio against viewer FLAC.
    index = next(i for i,r in enumerate(train.uttrs.rows) if r['viewer_split']=='train.100' and r['viewer_row']==0)
    row = train.uttrs.rows[index]
    url = f'https://huggingface.co/datasets/{train.uttrs.repository}/resolve/{train.uttrs.revision}/{row["shard"]}'
    with fsspec.open(url, block_size=65536, cache_type='readahead') as source:
        data = pq.ParquetFile(source).read_row_group(0, columns=['audio', 'id']).to_pylist()[0]
    assert data['id'] == row['id']
    original_pcm, sr = sf.read(io.BytesIO(data['audio']['bytes']), dtype='int16')
    viewer_pcm, vr = sf.read(train.uttrs[index], dtype='int16')
    assert sr == vr == 16000 and np.array_equal(original_pcm, viewer_pcm)
    print('Pinned Parquet and viewer decoded PCM are bit-identical', flush=True)
    records, mixtures, targets = [], [], []
    with tempfile.TemporaryDirectory(prefix='spatialnet_parity_', dir='/dev/shm') as directory:
        local = LibriCSSDataset.__new__(LibriCSSDataset)
        local.__dict__.update(train.__dict__)
        local.uttrs = LocalFiles(train.uttrs, directory, '.flac')
        local.rirs = LocalFiles(train.rirs, directory, '.npz')
        seeds = []
        for count in (1, 2, 3):
            seed = next(s for s in range(2026, 2200) if len(train.uttrs.selected_indices(s)) == count)
            seeds.append(seed)
        for i, seed in enumerate(seeds):
            begin = time.perf_counter()
            x, y, meta = train[(i, seed)]
            lx, ly, lm = local[(i, seed)]
            assert torch.equal(x, lx) and torch.equal(y, ly) and meta == lm
            assert x.shape == (7, 64000) and y.shape == (2, 7, 64000)
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            records.append(dict(seed=seed, num_speakers=meta['num_spk'], bit_exact=True,
                shape=list(x.shape), target_shape=list(y.shape), seconds=time.perf_counter()-begin))
            mixtures.append(x); targets.append(y[:, 0])
            print(json.dumps(records[-1]), flush=True)
    config = paper_config('small', True)
    model = SpatialSystem(config).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    step = train_batch(model, optimizer, torch.stack(mixtures[:2]), torch.stack(targets[:2]), 'cuda')
    assert np.isfinite(step['loss'])
    result = dict(status='verified_full_source_streaming_transport_and_original_mixer',
        audit=audit, parity=records, parquet_pcm_identity=dict(utterance=row['id'], bit_exact=True),
        actual_full_model_gradient=step, model_parameters=sum(p.numel() for p in model.parameters()),
        seconds=time.perf_counter()-start, config_sha256=digest(config_path),
        source_hashes={p:digest(p) for p in ['baselines/spatialnet/streaming_data.py',
            'scripts/prepare_spatialnet_public_assets.py', 'scripts/validate_spatialnet_streaming.py',
            'vendor/nbss/data_loaders/libricss.py', 'vendor/nbss/generate_rirs.py']},
        original_paper_reproduction=False, full_training_completed=False)
    Path('results/logs/spatialnet_streaming_validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','model_parameters','seconds']}), flush=True)


if __name__ == '__main__':
    main()
