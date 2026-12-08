"""Evaluate a source-independent virtual array on the frozen square-trained Small model."""
from pathlib import Path
import sys

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'practical-20261208'))
from phase_room_rotation import forward, p
from phase_room_audio import RoomAudio


def interpolate(wave, xyz, virtual):
    """Wiener interpolation with the isotropic 3D diffuse-field covariance."""
    freq, _, spectra = signal.stft(wave.T, fs=p.R.FS, nperseg=256, noverlap=128)
    centered = xyz - xyz.mean(axis=0)

    def covariance(a, b):
        distance = np.linalg.norm(a[:, None] - b[None, :], axis=2)
        return np.sinc((2 * freq / 343)[:, None, None] * distance)

    weights = np.linalg.solve(covariance(centered, centered) + 0.001 * np.eye(len(xyz)),
                              covariance(centered, virtual))
    estimate = np.einsum('fcv,cft->vft', weights, spectra)
    _, time_signal = signal.istft(estimate, fs=p.R.FS, nperseg=256, noverlap=128)
    return time_signal[:, :len(wave)].T.astype(np.float32)


def main():
    r = p.R
    angles = 0.3 + np.arange(4) * np.pi / 2
    virtual = 0.045 * np.stack((np.cos(angles), np.sin(angles), np.zeros(4)), axis=1)
    scope, template = p.native.setup()
    model = forward(scope['gd'], scope['rest'], scope['hp'], scope['ut'])
    params = r.tree_load(p.PARENT, template)[0]
    fns = r.make_fns(scope['gd'], scope['rest'], scope['hp'], scope['ut'])
    room = RoomAudio(p, fns)
    window = r.Window()
    window.shards = {0: r.load_shard(r.VALBANK)}
    window.keys, window.counts = [0], [len(window.shards[0]['length'])]
    pool = r.load_pool(r.val_pool_files(96), threads=1)
    results = []
    for seed in (61553, 41173):
        for channels in (4, 7):
            batch = r.assemble(np.random.default_rng(seed + channels), channels, 128,
                               window, pool, label_empty_context=True)
            speech = batch['keep_s'].astype(bool)
            xyz = batch['mics']
            virtual_mpe = np.tile(r.mpe_batch(virtual[None]).astype('f4'), (len(speech), 1, 1))
            for propagation, wave in [('direct', room.direct(batch)),
                                      ('reverberant', fns['wave'](r.to_device(batch)))]:
                wave = np.asarray(wave)
                def transform(order):
                    return np.stack([interpolate(w, pos[order], virtual) for w, pos in zip(wave, xyz)])
                consistent = transform(np.arange(channels))
                np.testing.assert_allclose(interpolate(wave[0, :, ::-1], xyz[0, ::-1]+1.5, virtual),
                                           consistent[0], atol=1e-6)
                for route, audio, mpe in [('native', wave, batch['mpe']),
                                          ('virtual', consistent, virtual_mpe),
                                          ('mismatched', transform(np.roll(np.arange(channels), 1)), virtual_mpe)]:
                    logits = np.concatenate([np.asarray(model(params, audio[i:i+8], mpe[i:i+8])[0])
                                             for i in range(0, len(audio), 8)])
                    assert np.isfinite(logits).all()
                    pred = np.stack((logits[:, :r.NO_AZ].argmax(1), logits.argmax(1)), axis=1)
                    score = p.G._gate3d_azimuth_metrics(pred[speech], batch['truth'][speech, 0], r.grids()[0])
                    results.append(dict(seed=seed, channels=channels, propagation=propagation, route=route,
                                        silent_n=int((~speech).sum()), silent_correct=int((pred[~speech,1]==r.NO_AZ).sum()),
                                        **score))
    r.write_json(HERE/'phase-interpolation.json', dict(checkpoint=p.native.sha(p.PARENT), results=results))


if __name__ == '__main__':
    main()
