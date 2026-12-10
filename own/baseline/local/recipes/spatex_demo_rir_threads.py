"""Isolate the RIR builder's thread count using author-distributed six-second reference audio."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyroomacoustics as pra
import soundfile as sf
import torch

from spatex_scene_seed import base, builder, dataset, read, root, sha, src, validation_seed


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def trace(row, count, folder):
    ds, _ = builder._make_dataset(6., 500, builder._subset_configs()[row['subset']])
    arrays = {}
    native_load = dataset._load_wav
    native_spatialize = dataset.spatialize_source
    source_files = []

    def load(path, *args):
        samples = native_load(path, *args)
        arrays['dry_' + str(len(source_files))] = samples.numpy().copy()
        source_files.append(dict(name=Path(path).name, sha256=sha(Path(path))))
        return samples

    def spatialize(*args, **kwargs):
        index = len([k for k in arrays if k.startswith('rir_')])
        arrays['rir_' + str(index)] = np.asarray(kwargs['rir']).copy()
        samples = native_spatialize(*args, **kwargs)
        arrays['image_' + str(index)] = samples.numpy().copy()
        return samples

    pra.constants.set('num_threads', count)
    with patch.object(dataset, '_compose_sample_seed', validation_seed), patch.object(dataset, '_load_wav', load), patch.object(dataset, 'spatialize_source', spatialize):
        sample = ds[int(row['source_scene'])]
    meta = sample['metadata']
    assert meta['sample_seed'] == 42 + int(row['source_scene']) and meta['azim_deg'] == row['azimuth']
    n = row['microphones']
    assert np.array_equal(meta['mic_xyz'][:n], row['mic_xyz'])
    assert len(source_files) == 4 and 'rir_2' in arrays
    scores = {}
    for role in ('target', 'mixture'):
        samples = sample[role][:n]
        arrays[role] = samples.numpy().copy()
        path = root / 'data/spatex-author-scenes' / (row['id'] + '-' + role + '.wav')
        assert sha(path) == row['source_hashes'][role]
        reference, rate = sf.read(str(path), dtype='int16', always_2d=True)
        actual = builder._to_int16(samples).numpy().T
        assert rate == 8000 and actual.shape == reference.shape == (48000, n)
        arrays['pcm_' + role] = actual.copy()
        diff = actual.astype('int32') - reference
        scores[role] = dict(samples=actual.size, different=int(np.count_nonzero(diff)),
                            max_abs_pcm16=int(np.abs(diff).max()), author_sha256=sha(path))
    target = folder / ('rir-threads-' + str(count) + '.npz')
    np.savez_compressed(target, **arrays)
    return dict(threads=count, source_files=source_files, archive_sha256=sha(target),
                signals={k: digest(v) for k,v in arrays.items()}, compared_with_author_pcm=scores)


def run(scene):
    torch.set_num_threads(1)
    default = pra.constants.get('num_threads')
    assert 'PRA_NUM_THREADS' not in os.environ and os.environ['OMP_NUM_THREADS']=='1'
    assert default > 1 and pra.__version__=='0.9.0'
    official = read(src / 'docs/demo/manifest.json')
    row, = [r for r in official['scenes'] if r['id'] == scene]
    folder = root / 'outputs/spatex-demo-rir-threads' / scene
    folder.mkdir(parents=True, exist_ok=True)
    path = base / 'evidence/inputs' / ('spatex-demo-rir-threads-' + scene + '.json')
    if path.exists():
        completed = read(path)
        assert completed['script_sha256'] == sha(Path(__file__))
        for r in completed['runs']:
            assert sha(folder / ('rir-threads-' + str(r['threads']) + '.npz')) == r['archive_sha256']
        print('Verified', scene, flush=True)
        return
    if scene=='matched':
        assert read(base/'evidence/inputs/spatex-demo-rir-threads-fixed.json')['runs'][0]['threads']==default
    builder.COMMON['input_dir'] = str(root / 'data/libri-verified/LibriSpeech')
    try:
        runs = [trace(row, count, folder) for count in (default, 1)]
    finally:
        pra.constants.set('num_threads', default)
    assert runs[0]['source_files']==runs[1]['source_files']
    historical, = [r for r in read(base/'evidence/inputs/spatex-published-scene-seeds.json')['results'] if r['scene']==scene]
    for role in ('target','mixture'):
        assert historical['signals'][role]['reconstructed_pcm_sha256'] == runs[0]['signals']['pcm_'+role]
    files=[folder/('rir-threads-'+str(r['threads'])+'.npz') for r in runs]
    differences={}
    with np.load(files[0],allow_pickle=False) as first, np.load(files[1],allow_pickle=False) as second:
        assert first.files==second.files
        for key in first.files:
            a, b=first[key],second[key]
            assert a.shape==b.shape and a.dtype==b.dtype
            differences[key]=dict(samples=a.size, changed=int(np.count_nonzero(a!=b)),
                                  maximum_absolute=float(np.abs(a.astype('float64')-b).max()))
    assert all(differences['dry_'+str(i)]['changed']==0 for i in range(4))
    import pyroomacoustics.parameters
    import pyroomacoustics.simulation.ism
    rec=dict(scene=scene,default_threads=default,torch_threads=torch.get_num_threads(),
             version=pra.__version__,parameters_sha256=sha(Path(pyroomacoustics.parameters.__file__)),
             ism_sha256=sha(Path(pyroomacoustics.simulation.ism.__file__)),source_sha256=sha(Path(dataset.__file__)),
             script_sha256=sha(Path(__file__)),runs=runs,intermediate_differences=differences,
             scope='One controlled change in the released RIR builder on the same source audio, seed and geometry. '
                   'The original author machine thread count is unknown.')
    path.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print(scene,default,differences['rir_0'],[r['compared_with_author_pcm'] for r in runs],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=('fixed','matched'))
    run(parser.parse_args().scene)
