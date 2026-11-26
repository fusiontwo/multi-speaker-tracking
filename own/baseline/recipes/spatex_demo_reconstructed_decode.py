"""Track the recovered scene generator through the unchanged author demo decoder."""
import argparse
import json
import sys
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from spatex_scene_seed import base, builder, dataset, read, root, sha, src, validation_seed
from pact import extract, load_model
from src.training.external_baseline_common import reference_channel_paper_metrics


def tensor(data):
    return torch.from_numpy(data.T.copy()).unsqueeze(0)


def signal_error(output, reference):
    difference = np.abs(output.astype(np.float64) - reference.astype(np.float64))
    return dict(samples=output.size, exact=int(np.count_nonzero(difference == 0)),
                mean_absolute=float(difference.mean()), maximum_absolute=float(difference.max()))


def run(scene, published_geometry):
    torch.set_num_threads(1)
    demo = src/'docs/demo'
    manifest = read(demo/'manifest.json')
    row, = [r for r in manifest['scenes'] if r['id'] == scene]
    graphs = read(base/'evidence/inputs/spatex-published-scenes.json')
    original, = [r for r in graphs['scenes'] if r['scene'] == scene]
    assert sha(demo/'manifest.json') == graphs['manifest_sha256']
    assert sha(src/'checkpoints/spatex_variable.pt') == manifest['checkpoint_sha256'] == graphs['model_sha256']
    assert sha(src/'configs/spatex_variable.json') == manifest['configuration_sha256']
    revision = read(base/'locks/sources.json')['spatex']['commit']
    subprocess.run(['git','-C',src,'diff','--quiet',revision,'--','src','pact','configs','scripts/build_demo.py'],check=True)
    assert sha(Path(dataset.__file__)) == read(base/'evidence/inputs/spatex-published-scene-seeds.json')['dataset_source_sha256']
    generator_receipt = base/'evidence/inputs'/('spatex-published-unmatched-geometry.json' if published_geometry else
                                              'spatex-published-scene-seeds.json')
    before, = [r for r in read(generator_receipt)['results'] if r['scene'] == scene]
    dest = root/'outputs/spatex-demo-reconstructed-decode'/(scene + ('-published-coordinates' if published_geometry else ''))
    dest.mkdir(parents=True,exist_ok=True)
    key = dict(command_python=sys.executable, torch=torch.__version__, source_commit=revision,
               model_sha256=graphs['model_sha256'], configuration_sha256=manifest['configuration_sha256'],
               generator_receipt_sha256=sha(generator_receipt), scene=scene, original_wavs=row['source_hashes'],
               seed=before['sample_seed'], published_geometry=published_geometry)
    saved = dest/'results.json'
    output = dest/'estimate.npy'
    if saved.exists():
        record = read(saved)
        assert key == record['configuration'] and sha(output) == record['estimate_sha256']
        print('Verified', dest.name, flush=True)
        return
    builder.COMMON['input_dir'] = str(root/'data/libri-verified/LibriSpeech')
    ds, _ = builder._make_dataset(row['duration'],500,builder._subset_configs()[row['subset']])
    native_array = ds._sample_array

    def coordinates(*args):
        n, geometry, xyz = native_array(*args)
        if published_geometry:
            assert scene == 'unmatched' and xyz.shape == (row['microphones'],3)
            xyz = xyz.new_tensor(row['mic_xyz'])
        return n, geometry, xyz

    with patch.object(dataset,'_compose_sample_seed',validation_seed), patch.object(ds,'_sample_array',coordinates):
        sample = ds[int(row['source_scene'])]
    meta = sample['metadata']
    n = row['microphones']
    assert meta['sample_seed'] == before['sample_seed'] and meta['n_valid_mics'] == n
    assert meta['azim_deg'] == row['azimuth'] and meta['rt60'] == row['rt60'] and meta['sir_db'] == row['input_sir_db']
    xyz = torch.tensor(meta['mic_xyz'][:n],dtype=torch.float32).unsqueeze(0)
    assert float(np.abs(xyz[0].numpy()-np.array(row['mic_xyz'])).max()) == before['max_abs_coordinate_error_m']
    inputs = {}
    generated = {}
    authored = {}
    for role in ('target','mixture'):
        official_wav = root/'data/spatex-author-scenes'/(scene+'-'+role+'.wav')
        assert sha(official_wav) == row['source_hashes'][role]
        pcm, rate = sf.read(official_wav,dtype='int16',always_2d=True)
        previous_pcm, previous_rate = sf.read(root/'outputs/spatex-author-scenes'/scene/('published-'+role+'.wav'),
                                               dtype='int16',always_2d=True)
        assert rate == previous_rate == 8000 and np.array_equal(pcm,previous_pcm)
        recreated = builder._to_int16(sample[role][:n]).T.contiguous().numpy()
        assert recreated.shape == pcm.shape == (48000,n)
        generated[role] = tensor(recreated.astype(np.float32)/32768.)
        authored[role] = tensor(pcm.astype(np.float32)/32768.)
        recreated_wav = dest/(role+'.wav')
        sf.write(recreated_wav,recreated,rate,subtype='PCM_16')
        inputs[role] = dict(recreated_file_sha256=sha(recreated_wav),pcm_error=signal_error(recreated,pcm))
    net = load_model(src/'configs/spatex_variable.json',src/'checkpoints/spatex_variable.pt','cpu')
    with torch.inference_mode():
        prediction = extract(net,generated['mixture'],xyz,meta['azim_deg'])
    raw_prediction = prediction[0].numpy().T
    control_path = root/'outputs/spatex-author-scenes'/scene/'estimate.npy'
    assert sha(control_path) == original['computed_array_sha256']
    control = np.load(control_path,allow_pickle=False)
    author_path = demo/row['multichannel_download']
    assert sha(author_path) == original['released_output_sha256']
    author, rate = sf.read(author_path,dtype='float32',always_2d=True)
    assert rate == 8000 and author.shape == control.shape == raw_prediction.shape and np.isfinite(raw_prediction).all()
    metrics = {}
    for name, estimate in [('published',tensor(author)),('author_input_control',tensor(control)),('reconstructed',prediction)]:
        result = reference_channel_paper_metrics(authored['mixture'],estimate,authored['target'])
        metrics[name] = {k:float(v[0]) for k,v in result.items()}
    np.save(output,raw_prediction,allow_pickle=False)
    record = dict(configuration=key,inputs=inputs,author_estimate_sha256=sha(author_path),
                  original_input_control_sha256=sha(control_path),estimate_sha256=sha(output),microphones=n,
                  regenerated_vs_author_input_control=signal_error(raw_prediction,control),
                  regenerated_vs_published=signal_error(raw_prediction,author),control_vs_published=signal_error(control,author),
                  measurements_on_author_mixture_and_target=metrics)
    pending = saved.with_suffix('.pending')
    pending.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    pending.replace(saved)
    print(dest.name,record['regenerated_vs_author_input_control'],{k:v['reference_scale_invariant_signal_noise_ratio_i'] for k,v in metrics.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=('fixed','matched','unmatched'))
    parser.add_argument('--published-geometry',action='store_true')
    args=parser.parse_args()
    if args.published_geometry and args.scene != 'unmatched':
        parser.error('The geometry intervention applies to the unmatched array.')
    run(args.scene,args.published_geometry)
