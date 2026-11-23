"""Compare the file CLI and local objective to the released JAX model on separate windows."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import soundfile as sf
from flax import nnx

from baselines.phasecoder import train
from baselines.phasecoder.extractor import HEADS, VENDOR, PhaseCoderExtractor
from phasecoder_jax import checkpoint_utils, model_hparams, phasecoder_model, utils


def native_restore(root):
    released = VENDOR / 'checkpoints/v1'
    template = phasecoder_model.PhasecoderModel(nnx.Rngs(params=87), model_hparams.HParams())
    with ocp.StandardCheckpointer() as saver:
        saver.save(root / 'template', nnx.state(template))
        saver.wait_until_finished()
    overlay = root / 'checkpoint'
    overlay.mkdir()
    for p in released.iterdir():
        (overlay / p.name).symlink_to(p.resolve())
    for name in ('_METADATA', '_CHECKPOINT_METADATA'):
        if not (overlay / name).exists():
            (overlay / name).write_bytes((root / 'template' / name).read_bytes())
    return checkpoint_utils.load_model(overlay)


def released_loss(model, wave, geometry, labels):
    az, distance, el, _ = model(utils.get_mag_phase_features(wave), geometry, train=False)
    idx = jnp.arange(len(wave))
    return -(jnp.log(az[idx, labels[:, 0]]) + jnp.log(el[idx, labels[:, 1]])
             + .5 * jnp.log(distance[idx, labels[:, 2]])).mean()


def main():
    import subprocess
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir='/dev/shm') as tmp:
        root = Path(tmp)
        wave = np.random.default_rng(219).standard_normal((8123, 3)).astype('float32') * .11
        xyz = np.array([[0, 0, .04], [.05, 0, -.02], [0, .04, 0]])
        sf.write(root/'two.wav', wave, 16000, subtype='FLOAT')
        (root/'geometry.json').write_text(json.dumps(dict(positions_m=xyz.tolist(), source='synthetic ordered array')))
        subprocess.run([sys.executable, '-m', 'baselines.phasecoder.run', '--input', str(root/'two.wav'),
                        '--geometry', str(root/'geometry.json'), '--output', str(root/'run.json')], check=True)
        model = native_restore(root)
        geometry = phasecoder_model.arbitrary_mic_geometry_embeddings(xyz)
        features = utils.get_mag_phase_features(wave[:8000].reshape(2,4000,3))
        reference = [checkpoint_utils.eval_step(model, f[None], geometry) for f in features]
        with np.load(root/'run.npz') as actual:
            assert actual['start_sample'].tolist() == [0, 4000] and int(actual['unscored_tail_samples']) == 123
            errors = {k: float(np.abs(np.concatenate([r[i] for r in reference])-actual[k]).max())
                      for i,k in enumerate(HEADS)}
        labels = jnp.array([[0, 8, 3], [18, 5, 10]])
        geom = jnp.broadcast_to(geometry, (2, *geometry.shape))
        audio = jnp.asarray(wave[:8000].reshape(2,4000,3))
        adapter = PhaseCoderExtractor()
        losses, gradients = [], []
        for fn, net in ((released_loss, model), (train.objective, adapter.model)):
            loss, grad = nnx.value_and_grad(fn)(net, audio, geom, labels)
            losses.append(float(loss))
            gradients.append({k:np.asarray(v[...]) for k,v in nnx.to_flat_state(grad)})
        a,b = gradients
        assert a.keys()==b.keys()
        max_abs = { '/'.join(map(str,k)):float(np.abs(a[k]-b[k]).max()) for k in a}
        norm = np.sqrt(sum(np.square(g.astype(float)).sum() for g in a.values()))
        error = np.sqrt(sum(np.square(a[k].astype(float)-b[k]).sum() for k in a))
        assert max(errors.values()) < 1e-4 and abs(losses[0]-losses[1]) < 2e-5 and error/norm < 1e-5
        data = dict(seed=219, samples=len(wave), starts=[0,4000], unscored_tail=123,
                    cli_vs_official_single_window_max_abs=errors, official_probability_CE=losses[0],
                    local_logit_CE=losses[1], parameter_gradient_relative_L2=float(error/norm),
                    parameter_gradient_max_abs=max_abs, trainable_leaves=len(a))
        args.output.write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
