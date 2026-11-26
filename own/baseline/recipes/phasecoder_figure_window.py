"""Measure the released notebook's time-window formula against the published Figure 4 audio."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from phasecoder_jax import checkpoint_utils, model_hparams, phasecoder_model, utils
from phasecoder_frames import LOCATA_NAO_EIGHT


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    release = root/'src/phasecoder'
    notebook, = (release/'colabs').glob('*.ipynb')
    revision = read(base/'locks/sources.json')['phasecoder']['commit']
    published = subprocess.check_output(['git','-C',release,'show',revision+':'+str(notebook.relative_to(release))])
    assert published == notebook.read_bytes()
    assert any('total_samples = (num_frames - 1) * hparams.hop_size + hparams.window_size' in ''.join(c['source']) for c in read(notebook)['cells'])
    control = root/'outputs/phase-figure4-markers-primary'
    metadata = read(control/'recordings.json')
    assert sha(control/'probabilities.npz') == metadata['probabilities_sha256']
    assert sha(Path(phasecoder_model.__file__)) == metadata['model_sha256']
    recording = read(evidence/'phase-figure4-clock.json')['audio']
    wav = args.raw_directory/recording['file']
    assert sha(wav) == recording['sha256'] == metadata['source_sha256']
    rate, pcm = wavfile.read(wav, mmap=True)
    assert rate == 48000 and pcm.shape[1] == 12
    audio = pcm[:,:8].astype(np.float32)
    if pcm.dtype.kind == 'i':
        audio /= float(-int(np.iinfo(pcm.dtype).min))
    wave = resample_poly(audio, 1, 3, axis=0)
    h = model_hparams.HParams()
    paper_length = 4000
    notebook_length = (h.num_frames-1)*h.hop_size + h.window_size
    ticks = [t for t in metadata['ticks'] if t*2560+notebook_length <= len(wave)]
    pilot_ticks = [0,29]
    assert set(pilot_ticks) <= set(ticks)
    baseline = np.load(control/'probabilities.npz',allow_pickle=False)['azimuth']
    marker_file = evidence/'phase-figure4-raster-markers.json'
    assert sha(marker_file) == metadata['markers_sha256']
    markers = {r['tick']:r['angle'] for r in read(marker_file)['points']}
    pilot_folder = root/'outputs/phase-figure4-notebook-window-pilot'
    if args.pilot:
        ticks = pilot_ticks
    output = args.output/'probabilities.npz'
    record = args.output/'recordings.json'
    if record.is_file():
        previous = read(record)
        assert previous['python'] == sys.executable and previous['source_sha256'] == sha(wav)
        assert previous['model_sha256'] == metadata['model_sha256'] and previous['official_commit'] == revision
        assert previous['notebook_sha256'] == sha(notebook) and previous['notebook_formula_samples'] == notebook_length
        assert previous['previous_raw_receipt_sha256'] == sha(control/'recordings.json')
        assert previous['ticks'] == ticks and previous['probabilities_sha256'] == sha(output)
        with np.load(output,allow_pickle=False) as saved:
            assert saved['ticks'].tolist() == ticks and saved['azimuth'].shape == baseline[ticks].shape
        print('Verified',len(ticks),'recorded windows',flush=True)
        return
    retained = {}
    if not args.pilot:
        tested = read(pilot_folder/'recordings.json')
        assert tested['python'] == sys.executable and tested['source_sha256'] == sha(wav)
        assert tested['notebook_sha256'] == sha(notebook) and tested['ticks'] == pilot_ticks
        assert tested['probabilities_sha256'] == sha(pilot_folder/'probabilities.npz')
        assert tested['pilot_four_thousand_matches_saved']
        with np.load(pilot_folder/'probabilities.npz',allow_pickle=False) as saved:
            retained.update(zip(pilot_ticks,saved['azimuth'],strict=True))
    needed = [tick for tick in ticks if tick not in retained]
    model = checkpoint_utils.load_model()
    geometry = phasecoder_model.arbitrary_mic_geometry_embeddings(LOCATA_NAO_EIGHT)
    def infer(group, length):
        windows = np.stack([wave[t*2560:t*2560+length] for t in group])
        padded = np.pad(windows,[(0,8-len(group)),(0,0),(0,0)])
        features = utils.get_mag_phase_features(jnp.asarray(padded),hparams=h)
        values = np.asarray(checkpoint_utils.eval_step(model,features,geometry)[0])[:len(group)]
        return int(features.shape[1]),values
    paper_frames = int(utils.get_mag_phase_features(jnp.zeros((1,paper_length,8)),hparams=h).shape[1])
    if args.pilot:
        _, standard = infer(needed,paper_length)
        assert np.array_equal(standard,baseline[needed])
    for i in range(0,len(needed),8):
        group = needed[i:i+8]
        frames, values = infer(group,notebook_length)
        retained.update(zip(group,values,strict=True))
    post = np.stack([retained[t] for t in ticks])
    args.output.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(output,azimuth=post,ticks=ticks)
    predicted = np.linspace(-180,180,37)
    plotted = [t for t in ticks if t in markers]
    results = {}
    for name,probs in [('paper',baseline[ticks]),('notebook',post)]:
        selected = probs[[i for i,t in enumerate(ticks) if t in markers]]
        error=np.abs((predicted[selected[:,:37].argmax(axis=1)]-np.array([markers[t] for t in plotted])+180)%360-180)
        results[name]=dict(exact=int(np.count_nonzero(error==0)),within_ten=int(np.count_nonzero(error<=10)),
                           no_source=int(np.count_nonzero(selected.argmax(axis=1)==37)),mean_absolute_difference_deg=float(error.mean()))
    receipt=dict(python=sys.executable, source_sha256=sha(wav), model_sha256=metadata['model_sha256'],
                 notebook_sha256=sha(notebook),official_commit=revision, notebook_formula_samples=notebook_length,
                 paper_samples=paper_length,notebook_stft_frames=frames,paper_stft_frames=paper_frames,
                 pilot_four_thousand_matches_saved=True, previous_raw_receipt_sha256=sha(control/'recordings.json'),
                 probabilities_sha256=sha(output),ticks=ticks,plotted_ticks=plotted, fresh_notebook_ticks=needed,
                 changed_probabilities=int(np.count_nonzero(post!=baseline[ticks])), compared=results)
    record.write_text(json.dumps(receipt,indent=2)+'\n')
    print(frames,paper_frames,len(ticks),len(plotted),results,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--raw-directory',type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args())
